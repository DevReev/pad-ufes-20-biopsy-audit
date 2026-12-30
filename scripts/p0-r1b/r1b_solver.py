#!/usr/bin/env python3
"""r1b_solver.py -- L2 logistic batch solver for p0-r1b.

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
Stamp:  RESEARCH ONLY - NON-COMMERCIAL

Two routes with the same mathematical model as the P1 engine
(rob_engine.fit_l2_logistic / fit_predict_proba):
  * "scipy": standardise on training rows, L-BFGS-B via rob_engine (reference,
    bit-compatible with the P1 runs);
  * "torch": standardise on training rows in float64, then fit all requested
    penalties at once with a batched float64 L-BFGS (GPU when available,
    CPU otherwise).  Fits do not depend on pooling, so callers fit every
    penalty once and reuse the probabilities for max and mean pooling.

No data are read or written by this module.
"""
from __future__ import annotations

import numpy as np

import rob_engine as E


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def resolve_device(prefer="auto"):
    import torch
    if prefer in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if str(prefer).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(str(prefer))


def _forward_loss_torch(Z, y_col, theta, lambdas):
    """Mean logistic loss + 0.5*lambda*||w||^2 for each column (no grad)."""
    import torch
    d = Z.shape[1]
    w = theta[:d]
    b = theta[d:d + 1]
    z = Z @ w + b
    loss = (torch.logaddexp(torch.zeros_like(z), z) - y_col * z).mean(dim=0)
    loss = loss + 0.5 * lambdas * (w * w).sum(dim=0)
    return loss


def _eval_loss_grad_torch(Z, y_col, theta, lambdas):
    import torch
    n, d = Z.shape
    w = theta[:d]
    b = theta[d:d + 1]
    z = Z @ w + b
    loss = (torch.logaddexp(torch.zeros_like(z), z) - y_col * z).mean(dim=0)
    loss = loss + 0.5 * lambdas * (w * w).sum(dim=0)
    p = torch.sigmoid(z)
    gz = (p - y_col) / float(n)
    gw = Z.T @ gz + lambdas.view(1, -1) * w
    gb = gz.sum(dim=0, keepdim=True)
    grad = torch.cat([gw, gb], dim=0)
    return loss, grad


def batched_lbfgs_torch(Z, y, lambdas, *, max_iter=5000, gtol=1e-10,
                        ftol=1e-15, memory=40, c1=1e-4, max_ls=30):
    """Fit L2 logistic for every penalty in `lambdas` at once (float64).

    Z: torch.float64 (n, d) standardised training matrix.
    y: torch.float64 (n,) 0/1 labels.
    lambdas: torch.float64 (L,) penalties.
    Converged columns are dropped from the active batch (column compaction):
    each penalty's iterate is identical to running it alone, but late
    iterations after large penalties converge only compute active columns.
    Returns (theta (d+1, L), info dict).  theta[:d] weights, theta[d] bias.
    """
    import torch
    if Z.dtype != torch.float64 or y.dtype != torch.float64:
        raise RuntimeError("batched_lbfgs_torch_requires_float64")
    n, d = int(Z.shape[0]), int(Z.shape[1])
    L = int(lambdas.numel())
    device = Z.device
    y_col = y.view(n, 1)
    lam_all = lambdas.view(-1)
    theta_full = torch.zeros(d + 1, L, dtype=torch.float64, device=device)
    if L == 0:
        return theta_full, {"n_iter": 0, "n_columns": 0,
                            "n_failed_columns": 0,
                            "n_converged_columns": 0,
                            "n_unconverged_columns": 0,
                            "final_max_grad_inf": None,
                            "iterations_per_column": []}
    act = torch.arange(L, dtype=torch.long, device=device)
    theta = theta_full[:, act]
    lam = lam_all[act]
    loss, grad = _eval_loss_grad_torch(Z, y_col, theta, lam)
    S, Y, RHO = [], [], []
    n_iter = 0
    n_failed = 0
    n_conv = 0
    iter_conv = torch.zeros(L, dtype=torch.long, device=device)
    for it in range(int(max_iter)):
        if int(act.numel()) == 0:
            break
        n_iter = it + 1
        q = grad.clone()
        alphas = []
        for s, yv, rho in reversed(list(zip(S, Y, RHO))):
            a = rho * (s * q).sum(dim=0)
            alphas.append(a)
            q = q - yv * a.view(1, -1)
        if S:
            s_last = S[-1]
            y_last = Y[-1]
            yy = (y_last * y_last).sum(dim=0)
            sy = (s_last * y_last).sum(dim=0)
            gamma = torch.where(yy > 0, sy / torch.clamp(yy, min=1e-300),
                                torch.ones_like(yy))
            gamma = torch.where(gamma > 0, gamma, torch.ones_like(gamma))
        else:
            gamma = torch.ones(int(act.numel()), dtype=torch.float64,
                               device=device)
        r = q * gamma.view(1, -1)
        for (s, yv, rho), a in zip(zip(S, Y, RHO), reversed(alphas)):
            bta = rho * (yv * r).sum(dim=0)
            r = r + s * (a - bta).view(1, -1)
        direction = -r
        dg = (grad * direction).sum(dim=0)
        bad = dg >= 0
        direction = torch.where(bad.view(1, -1), -grad, direction)
        dg = torch.where(bad, -(grad * grad).sum(dim=0), dg)
        if it == 0:
            gnorm0 = grad.abs().max(dim=0).values
            alpha = torch.clamp(1.0 / torch.clamp(gnorm0, min=1e-12),
                                max=1.0)
        else:
            alpha = torch.ones(int(act.numel()), dtype=torch.float64,
                               device=device)
        accepted = torch.zeros(int(act.numel()), dtype=torch.bool,
                               device=device)
        theta_new = theta.clone()
        for _ls in range(int(max_ls)):
            trial = theta + direction * alpha.view(1, -1)
            loss_try = _forward_loss_torch(Z, y_col, trial, lam)
            ok = (~accepted) & (loss_try <= loss + c1 * alpha * dg)
            if bool(ok.any()):
                theta_new = torch.where(ok.view(1, -1), trial, theta_new)
            accepted = accepted | ok
            if bool(accepted.all()):
                break
            alpha = torch.where(accepted, torch.zeros_like(alpha),
                                alpha * 0.5)
        failed = ~accepted
        if bool(failed.any()):
            n_failed += int(failed.sum())
        loss_new, grad_new = _eval_loss_grad_torch(
            Z, y_col, theta_new, lam)
        s = theta_new - theta
        yv = grad_new - grad
        sy = (s * yv).sum(dim=0)
        valid = sy > 1e-14
        rho = torch.where(valid, 1.0 / torch.clamp(sy, min=1e-300),
                          torch.zeros_like(sy))
        S.append(s)
        Y.append(yv)
        RHO.append(rho)
        if len(S) > int(memory):
            S.pop(0)
            Y.pop(0)
            RHO.pop(0)
        gnorm = grad_new.abs().max(dim=0).values
        loss_chg = torch.abs(loss - loss_new)
        converged = (gnorm <= float(gtol)) | failed | (
            loss_chg <= float(ftol))
        theta_full[:, act] = theta_new
        if bool(converged.any()):
            iter_conv[act[converged]] = n_iter
        n_conv += int(converged.sum())
        keep = ~converged
        if bool(keep.any()):
            act = act[keep]
            theta = theta_new[:, keep]
            loss = loss_new[keep]
            grad = grad_new[:, keep]
            lam = lam_all[act]
            if S:
                S = [s_[:, keep] for s_ in S]
                Y = [y_[:, keep] for y_ in Y]
                RHO = [r_[keep] for r_ in RHO]
        else:
            act = act[:0]
    # unconverged remaining columns: theta_full already holds last iterate
    unconv = int((iter_conv == 0).sum())
    if int(act.numel()) > 0:
        theta_full[:, act] = theta
    try:
        theta_full_cpu = theta_full.detach().cpu()
        final_grad_inf = None
        if int(act.numel()) > 0:
            final_grad_inf = float(grad.abs().max().detach().cpu())
        iters = [int(x) if int(x) > 0 else int(max_iter)
                 for x in iter_conv.detach().cpu().tolist()]
    except Exception:  # noqa: BLE001
        final_grad_inf = None
        iters = []
    info = {"n_iter": int(n_iter), "n_columns": int(L),
            "n_failed_columns": int(n_failed),
            "n_converged_columns": int(n_conv),
            "n_unconverged_columns": int(unconv),
            "final_max_grad_inf": final_grad_inf,
            "iterations_per_column": iters}
    return theta_full, info


class FittedBatch:
    def __init__(self, solver, mu, sd, W, b, lambdas):
        self.solver = solver
        self.mu = mu
        self.sd = sd
        self.W = W
        self.b = b
        self.lambdas = [float(x) for x in lambdas]

    def predict(self, X_eval):
        return self.solver._predict(self, X_eval)


class BatchSolver:
    """Fit and predict L2 logistic models on a fixed design matrix X."""

    def __init__(self, X, mode="scipy", device="auto", **opts):
        self.mode = str(mode)
        self.opts = dict(opts)
        self.X_np = np.asarray(X, dtype=np.float64)
        if self.X_np.ndim != 2:
            raise ValueError("X must be 2-D")
        if self.mode == "torch":
            import torch
            self.device = resolve_device(device)
            self.X_t = torch.as_tensor(self.X_np, dtype=torch.float64,
                                       device=self.device)
        elif self.mode == "scipy":
            self.device = None
            self.X_t = None
        else:
            raise ValueError("unknown solver mode: %s" % self.mode)

    def fit(self, train_idx, y_train, lambdas):
        lambdas = [float(x) for x in lambdas]
        if not lambdas:
            raise ValueError("no lambdas requested")
        idx = np.asarray(train_idx, dtype=np.int64)
        y = np.asarray(y_train, dtype=np.float64).ravel()
        if idx.size != y.size:
            raise ValueError("train_idx/y length mismatch")
        if idx.size == 0 or self.X_np.shape[1] == 0:
            raise E.EvalError("empty_train_matrix", {})
        if self.mode == "scipy":
            Xtr = self.X_np[idx]
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0)
            sd = np.where(sd < E.SD_FLOOR, 1.0, sd)
            Z = (Xtr - mu) / sd
            max_iter = int(self.opts.get("max_iter", E.MAX_ITER))
            gtol = float(self.opts.get("gtol", E.GTOL))
            ftol = float(self.opts.get("ftol", E.FTOL))
            cols = []
            bs = []
            for lam in lambdas:
                w, b = E.fit_l2_logistic(Z, y, lam, max_iter=max_iter,
                                         gtol=gtol, ftol=ftol)
                cols.append(np.asarray(w, dtype=np.float64))
                bs.append(float(b))
            W = np.stack(cols, axis=1) if cols else np.zeros(
                (self.X_np.shape[1], 0))
            return FittedBatch(self, mu, sd, W, np.asarray(bs, dtype=np.float64),
                               lambdas)
        import torch
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        Xtr = self.X_t[idx_t]
        mu = Xtr.mean(dim=0)
        sd = Xtr.std(dim=0, unbiased=False)
        sd = torch.where(sd < float(E.SD_FLOOR), torch.ones_like(sd), sd)
        Z = (Xtr - mu) / sd
        y_t = torch.as_tensor(y, dtype=torch.float64, device=self.device)
        lam_t = torch.as_tensor(lambdas, dtype=torch.float64,
                                device=self.device)
        theta, info = batched_lbfgs_torch(Z, y_t, lam_t, **self.opts)
        W = theta[:self.X_np.shape[1]].contiguous()
        b = theta[self.X_np.shape[1]].contiguous()
        fit = FittedBatch(self, mu, sd, W, b, lambdas)
        fit.info = info
        return fit

    def _predict(self, fit, X_eval):
        if self.mode == "scipy":
            Xe = np.asarray(X_eval, dtype=np.float64)
            Z = (Xe - fit.mu) / fit.sd
            prob = E.sigmoid(Z @ fit.W + fit.b)
            return np.asarray(prob, dtype=np.float64)
        import torch
        if isinstance(X_eval, np.ndarray):
            Xe = torch.as_tensor(X_eval, dtype=torch.float64,
                                 device=self.device)
        else:
            Xe = X_eval
        Z = (Xe - fit.mu) / fit.sd
        with torch.no_grad():
            z = Z @ fit.W + fit.b
            prob = torch.sigmoid(z)
        return prob.detach().cpu().numpy().astype(np.float64)

    def predict(self, fit, eval_idx):
        idx = np.asarray(eval_idx, dtype=np.int64)
        if self.mode == "scipy":
            return self._predict(fit, self.X_np[idx])
        import torch
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        return self._predict(fit, self.X_t[idx_t])

    def predict_X(self, fit, X_eval):
        return self._predict(fit, np.asarray(X_eval, dtype=np.float64))


def _grad_inf_np(X_train, y_train, mu, sd, W, b, lam):
    Z = (np.asarray(X_train, dtype=np.float64) - np.asarray(mu)) / np.asarray(sd)
    y = np.asarray(y_train, dtype=np.float64).ravel()
    w = np.asarray(W, dtype=np.float64)
    bb = float(b)
    z = Z @ w + bb
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))
    gz = (p - y) / float(Z.shape[0])
    gw = Z.T @ gz + float(lam) * w
    gb = float(np.sum(gz))
    return float(max(np.max(np.abs(gw)), abs(gb)))


def solver_agreement_synthetic_and_real(X_train, y_train, X_eval, y_eval,
                                        pids_eval, lambdas, *,
                                        device="auto", pooling=("max", "mean"),
                                        seed=0, diagnose_scipy=False):
    """Compare torch float64 batched solver with the P1 scipy solver.

    Returns only aggregate differences and pass/fail flags, never AUROC values.
    """
    ref = BatchSolver(X_train, mode="scipy")
    fast = BatchSolver(X_train, mode="torch", device=device)
    fit_ref = ref.fit(np.arange(len(y_train)), y_train, lambdas)
    fit_fast = fast.fit(np.arange(len(y_train)), y_train, lambdas)
    p_ref = ref.predict_X(fit_ref, X_eval)
    p_fast = fast.predict_X(fit_fast, X_eval)
    long_ref = None
    if diagnose_scipy:
        long_ref = BatchSolver(X_train, mode="scipy", max_iter=5000,
                               gtol=1e-10, ftol=1e-15)
        fit_long = long_ref.fit(np.arange(len(y_train)), y_train, lambdas)
        p_long = long_ref.predict_X(fit_long, X_eval)
    per_lambda = {}
    max_diff = 0.0
    max_long_diff = 0.0
    for li, lam in enumerate(lambdas):
        row = {"prob_max_abs_diff": float(np.max(np.abs(
            p_ref[:, li] - p_fast[:, li]))) if len(p_ref) else 0.0,
            "scipy_grad_inf": _grad_inf_np(
                X_train, y_train, fit_ref.mu, fit_ref.sd,
                fit_ref.W[:, li], fit_ref.b[li], lam)}
        if diagnose_scipy:
            row["scipy_long_grad_inf"] = _grad_inf_np(
                X_train, y_train, fit_long.mu, fit_long.sd,
                fit_long.W[:, li], fit_long.b[li], lam)
            row["scipy_long_prob_max_abs_diff"] = float(np.max(np.abs(
                p_ref[:, li] - p_long[:, li]))) if len(p_ref) else 0.0
        fast_w = (fit_fast.W[:, li].detach().cpu().numpy()
                  if hasattr(fit_fast.W, "detach") else fit_fast.W[:, li])
        fast_b = (float(fit_fast.b[li].detach().cpu())
                  if hasattr(fit_fast.b, "detach") else float(fit_fast.b[li]))
        row["torch_grad_inf"] = _grad_inf_np(
            X_train, y_train, fit_fast.mu.detach().cpu().numpy()
            if hasattr(fit_fast.mu, "detach") else fit_fast.mu,
            fit_fast.sd.detach().cpu().numpy()
            if hasattr(fit_fast.sd, "detach") else fit_fast.sd,
            fast_w, fast_b, lam)
        for pl in pooling:
            _, sc_ref, yl = E.patient_aggregate(pids_eval, y_eval,
                                               p_ref[:, li], pooling=pl)
            _, sc_fast, _ = E.patient_aggregate(pids_eval, y_eval,
                                                p_fast[:, li], pooling=pl)
            a_ref = E.auroc(yl, sc_ref)
            a_fast = E.auroc(yl, sc_fast)
            d = abs(float(a_ref) - float(a_fast))
            row["auroc_abs_diff_" + str(pl)] = d
            max_diff = max(max_diff, d)
            if diagnose_scipy:
                _, sc_long, _ = E.patient_aggregate(
                    pids_eval, y_eval, p_long[:, li], pooling=pl)
                a_long = E.auroc(yl, sc_long)
                d_long = abs(float(a_ref) - float(a_long))
                row["scipy_long_auroc_abs_diff_" + str(pl)] = d_long
                max_long_diff = max(max_long_diff, d_long)
        per_lambda[str(lam)] = row
    info = {"max_patient_auroc_abs_diff": float(max_diff),
            "tolerance": 1e-4,
            "pass": bool(max_diff <= 1e-4),
            "n_penalties": int(len(lambdas)),
            "poolings": list(pooling),
            "per_penalty": per_lambda,
            "fast_solver_info": getattr(fit_fast, "info", None),
            "scipy_solver_info": None}
    if diagnose_scipy:
        info["diagnose_scipy"] = True
        info["scipy_long_auroc_abs_diff_max"] = float(max_long_diff)
        info["scipy_long_max_iter"] = 5000
        info["scipy_long_gtol"] = 1e-10
    return info
