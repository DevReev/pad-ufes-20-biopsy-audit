#!/usr/bin/env python3
"""colab_stage1_agreement_synth.py -- standalone Colab T4 synthetic agreement check.

REPLICATION ON ISIC 2020 (PROTOCOL-R1, locked 2026-12-29 before scoring; not registered)
Stamp:  RESEARCH ONLY - NON-COMMERCIAL

Runs on a fresh Colab GPU VM with no repository files.  Compares the P1
reference solver (scipy L-BFGS-B, same objective/tolerances as rob_engine) with
the batched float64 torch L-BFGS solver on synthetic data under all 11
penalties and both poolings.  Prints only differences and pass/fail, never
AUROC values.  No dataset is read or written.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

import torch

LAMBDAS = [float(10.0 ** k) for k in range(-6, 5)]


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def scipy_fit_predict(Xtr, y, Xev, lam):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (Xtr - mu) / sd
    Ze = (Xev - mu) / sd
    y = np.asarray(y, dtype=np.float64).ravel()
    n, d = Z.shape

    def obj(theta):
        w = theta[:d]
        b = theta[d]
        z = Z @ w + b
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z)
                     + 0.5 * float(lam) * float(np.dot(w, w)))
        p = sigmoid_np(z)
        gz = (p - y) / float(n)
        gw = Z.T @ gz + float(lam) * w
        gb = float(np.sum(gz))
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = gw
        grad[d] = gb
        return loss, grad

    res = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "gtol": 1e-6, "ftol": 1e-12})
    w = res.x[:d]
    b = float(res.x[d])
    return sigmoid_np(Ze @ w + b)


def _forward_loss(Z, y_col, theta, lambdas):
    d = Z.shape[1]
    w = theta[:d]
    b = theta[d:d + 1]
    z = Z @ w + b
    loss = (torch.logaddexp(torch.zeros_like(z), z) - y_col * z).mean(dim=0)
    return loss + 0.5 * lambdas * (w * w).sum(dim=0)


def _loss_grad(Z, y_col, theta, lambdas):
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
    return loss, torch.cat([gw, gb], dim=0)


def torch_fit_predict(Xtr, y, Xev, lambdas, device="cuda"):
    dev = torch.device(device)
    Xt = torch.as_tensor(Xtr, dtype=torch.float64, device=dev)
    Xe = torch.as_tensor(Xev, dtype=torch.float64, device=dev)
    yt = torch.as_tensor(y, dtype=torch.float64, device=dev)
    lam = torch.as_tensor(lambdas, dtype=torch.float64, device=dev)
    mu = Xt.mean(dim=0)
    sd = Xt.std(dim=0, unbiased=False)
    sd = torch.where(sd < 1e-8, torch.ones_like(sd), sd)
    Z = (Xt - mu) / sd
    n, d = Z.shape
    L = lam.numel()
    y_col = yt.view(n, 1)
    theta = torch.zeros(d + 1, L, dtype=torch.float64, device=dev)
    loss, grad = _loss_grad(Z, y_col, theta, lam)
    active = torch.ones(L, dtype=torch.bool, device=dev)
    S, Y, RHO = [], [], []
    memory = 10
    for it in range(500):
        if not bool(active.any()):
            break
        q = grad.clone()
        alphas = []
        for s, yv, rho in reversed(list(zip(S, Y, RHO))):
            a = rho * (s * q).sum(dim=0)
            alphas.append(a)
            q = q - yv * a.view(1, -1)
        if S:
            yy = (Y[-1] * Y[-1]).sum(dim=0)
            sy = (S[-1] * Y[-1]).sum(dim=0)
            gamma = torch.where(yy > 0, sy / torch.clamp(yy, min=1e-300),
                                torch.ones_like(yy))
            gamma = torch.where(gamma > 0, gamma, torch.ones_like(gamma))
        else:
            gamma = torch.ones(L, dtype=torch.float64, device=dev)
        r = q * gamma.view(1, -1)
        for (s, yv, rho), a in zip(zip(S, Y, RHO), reversed(alphas)):
            bta = rho * (yv * r).sum(dim=0)
            r = r + s * (a - bta).view(1, -1)
        direction = -r
        dg = (grad * direction).sum(dim=0)
        bad = dg >= 0
        direction = torch.where(bad.view(1, -1), -grad, direction)
        dg = torch.where(bad, -(grad * grad).sum(dim=0), dg)
        direction = direction * active.view(1, -1).to(torch.float64)
        dg = torch.where(active, dg, torch.zeros_like(dg))
        if it == 0:
            gn = grad.abs().max(dim=0).values
            alpha = torch.clamp(1.0 / torch.clamp(gn, min=1e-12), max=1.0)
        else:
            alpha = torch.ones(L, dtype=torch.float64, device=dev)
        accepted = ~active
        theta_new = theta.clone()
        for _ in range(30):
            trial = theta + direction * alpha.view(1, -1)
            lt = _forward_loss(Z, y_col, trial, lam)
            ok = (~accepted) & (lt <= loss + 1e-4 * alpha * dg)
            if bool(ok.any()):
                theta_new = torch.where(ok.view(1, -1), trial, theta_new)
            accepted = accepted | ok
            if bool(accepted.all()):
                break
            alpha = torch.where(accepted, torch.zeros_like(alpha),
                                alpha * 0.5)
        failed = active & (~accepted)
        theta_new = torch.where(active.view(1, -1), theta_new, theta)
        loss_new, grad_new = _loss_grad(Z, y_col, theta_new, lam)
        s = theta_new - theta
        yv = grad_new - grad
        sy = (s * yv).sum(dim=0)
        valid = sy > 1e-14
        rho = torch.where(valid, 1.0 / torch.clamp(sy, min=1e-300),
                          torch.zeros_like(sy))
        S.append(s); Y.append(yv); RHO.append(rho)
        if len(S) > memory:
            S.pop(0); Y.pop(0); RHO.pop(0)
        gnorm = grad_new.abs().max(dim=0).values
        loss_chg = torch.abs(loss - loss_new)
        converged = (gnorm <= 1e-7) | failed | (loss_chg <= 1e-15)
        active = active & (~converged) & (~failed)
        theta = theta_new; loss = loss_new; grad = grad_new
    with torch.no_grad():
        Ze = (Xe - mu) / sd
        pr = torch.sigmoid(Ze @ theta[:d] + theta[d:d + 1])
    return pr.detach().cpu().numpy().astype(np.float64)


def group_patient_scores(probs, pids, pooling):
    out = {}
    for p, v in zip(pids, np.asarray(probs, dtype=np.float64)):
        out.setdefault(p, []).append(v)
    keys = sorted(out)
    if pooling == "max":
        sc = np.array([max(out[k]) for k in keys])
    else:
        sc = np.array([float(np.mean(out[k])) for k in keys])
    return keys, sc


def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA not available"
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    rng = np.random.default_rng(12345)
    n_tr, n_ev, d = 200, 120, 16
    X = rng.normal(size=(n_tr + n_ev, d))
    y = (rng.random(n_tr + n_ev) < 0.35).astype(np.float64)
    X[y == 1] += 0.7
    Xtr = X[:n_tr]
    ytr = y[:n_tr]
    Xev = X[n_tr:]
    yev = y[n_tr:].astype(np.int64)
    pids = ["SYN%04d" % (i % 60) for i in range(n_tr, n_tr + n_ev)]
    p_ref = np.stack([scipy_fit_predict(Xtr, ytr, Xev, lam)
                      for lam in LAMBDAS], axis=1)
    p_fast = torch_fit_predict(Xtr, ytr, Xev, LAMBDAS, device=device)
    max_diff = 0.0
    per_pen = {}
    for li, lam in enumerate(LAMBDAS):
        row = {"prob_max_abs_diff": float(np.max(np.abs(
            p_ref[:, li] - p_fast[:, li])))}
        for pl in ("max", "mean"):
            keys_r, sc_r = group_patient_scores(p_ref[:, li], pids, pl)
            keys_f, sc_f = group_patient_scores(p_fast[:, li], pids, pl)
            yl = np.array([max(yev[i] for i, p in enumerate(pids)
                               if p == k) for k in keys_r], dtype=np.int64)
            # one patient label per patient id
            lab = {}
            for p, yv in zip(pids, yev):
                lab[p] = max(lab.get(p, 0), int(yv))
            yl = np.array([lab[k] for k in keys_r], dtype=np.int64)
            a_r = float(roc_auc_score(yl, sc_r))
            a_f = float(roc_auc_score(yl, sc_f))
            diff = abs(a_r - a_f)
            row["auroc_abs_diff_" + pl] = diff
            max_diff = max(max_diff, diff)
        per_pen[str(lam)] = row
    res = {
        "task": "p0-r1b-stage1-agreement-synthetic-colab",
        "synthetic": True,
        "device": device, "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "auroc_values_printed": False,
        "max_patient_auroc_abs_diff": float(max_diff),
        "tolerance": 1e-4,
        "pass": bool(max_diff <= 1e-4),
        "n_penalties": len(LAMBDAS), "poolings": ["max", "mean"],
        "per_penalty": per_pen,
        "elapsed_s": round(float(time.time() - t0), 3),
    }
    print(json.dumps(res, sort_keys=True))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
