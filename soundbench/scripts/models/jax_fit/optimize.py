"""Unified GPU batched global + gradient optimization drivers for Soundbench.

Supports both:
- Zero-order batched GPU search (`sobol_explore`, `batched_de`, `batched_cmaes`,
  `run_gpu_global_fit`) for discontinuous/bifurcating nonlinear oscillators
  (stick-slip bowing, beating reeds, lip-valve brass).
- JAX autodiff gradient optimization (`run_gradient_fit` with `optax` Adam +
  cosine annealing and optional gradient clipping) for smooth differentiable
  models (wooden corpus radiators, linear waveguides, pickup/amp chains, residual
  noise beds).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats.qmc import Sobol


@dataclass
class GlobalFitResult:
    x: np.ndarray
    fun: float
    nfev: int
    wall_s: float
    history: list[dict] = field(default_factory=list)
    stage_stats: dict = field(default_factory=dict)


@dataclass
class GradientFitResult:
    params: Any
    fun: float
    steps: int
    wall_s: float
    history: list[tuple[int, float]] = field(default_factory=list)


def _to_unit(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip((x - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)


def _from_unit(u: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return lo + np.clip(u, 0.0, 1.0) * (hi - lo)


def _eval_chunked(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Evaluate candidate matrix X (N, D) in fixed-size GPU batches (padded to avoid XLA recompiles)."""
    n, _ = X.shape
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        chunk = X[start:start + batch_size]
        m = len(chunk)
        if m < batch_size:
            pad = np.repeat(chunk[-1:], batch_size - m, axis=0)
            vals = np.asarray(eval_batch_fn(np.vstack([chunk, pad])), dtype=np.float64)[:m]
        else:
            vals = np.asarray(eval_batch_fn(chunk), dtype=np.float64)
        vals = np.where(np.isfinite(vals), vals, 1e9)
        out[start:start + m] = vals
    return out


def sobol_explore(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    n_samples: int = 512,
    *,
    x0: np.ndarray | None = None,
    batch_size: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `n_samples` Sobol quasi-random candidates (plus optional `x0`) in GPU batches."""
    lo, hi = bounds[:, 0], bounds[:, 1]
    d = len(lo)
    m_pow = max(1, int(math.ceil(math.log2(max(2, n_samples)))))
    u = Sobol(d=d, scramble=True, seed=seed).random_base2(m_pow)[:n_samples]
    X = _from_unit(u, lo, hi)
    if x0 is not None:
        X[0] = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
    f = _eval_chunked(eval_batch_fn, X, batch_size)
    order = np.argsort(f)
    return X[order], f[order]


def batched_de(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    *,
    init_pop: np.ndarray | None = None,
    init_f: np.ndarray | None = None,
    popsize: int = 128,
    generations: int = 60,
    batch_size: int = 128,
    p_best: float = 0.15,
    seed: int = 0,
    callback: Callable[[int, float, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, list[dict]]:
    """Batched current-to-pbest/1/bin Differential Evolution in normalized [0, 1]^D space."""
    lo, hi = bounds[:, 0], bounds[:, 1]
    d = len(lo)
    rng = np.random.default_rng(seed)

    if init_pop is not None:
        U = _to_unit(init_pop[:popsize], lo, hi).copy()
        if len(U) < popsize:
            extra = rng.uniform(0.0, 1.0, size=(popsize - len(U), d))
            U = np.vstack([U, extra])
            f = _eval_chunked(eval_batch_fn, _from_unit(U, lo, hi), batch_size)
            nfev = popsize
        elif init_f is not None and len(init_f) >= popsize:
            f = np.asarray(init_f[:popsize], dtype=np.float64).copy()
            nfev = 0
        else:
            f = _eval_chunked(eval_batch_fn, _from_unit(U, lo, hi), batch_size)
            nfev = popsize
    else:
        U = rng.uniform(0.0, 1.0, size=(popsize, d))
        f = _eval_chunked(eval_batch_fn, _from_unit(U, lo, hi), batch_size)
        nfev = popsize

    p_count = max(2, int(round(p_best * popsize)))
    history = []
    idx_all = np.arange(popsize)

    for gen in range(1, generations + 1):
        order = np.argsort(f)
        pbest_idx = order[rng.integers(0, p_count, size=popsize)]
        r1 = rng.integers(0, popsize, size=popsize)
        r2 = rng.integers(0, popsize, size=popsize)
        r1 = np.where(r1 == idx_all, (r1 + 1) % popsize, r1)
        r2 = np.where((r2 == idx_all) | (r2 == r1), (r2 + 2) % popsize, r2)

        F = rng.uniform(0.4, 0.9, size=(popsize, 1))
        CR = rng.uniform(0.5, 0.95, size=(popsize, 1))

        V = U + F * (U[pbest_idx] - U) + F * (U[r1] - U[r2])
        V = np.where(V < 0.0, 0.5 * U, V)
        V = np.where(V > 1.0, 0.5 * (1.0 + U), V)
        V = np.clip(V, 0.0, 1.0)

        cross = rng.uniform(0.0, 1.0, size=(popsize, d)) < CR
        j_rand = rng.integers(0, d, size=popsize)
        cross[idx_all, j_rand] = True
        trial = np.where(cross, V, U)

        f_trial = _eval_chunked(eval_batch_fn, _from_unit(trial, lo, hi), batch_size)
        nfev += popsize

        improved = f_trial < f
        U = np.where(improved[:, None], trial, U)
        f = np.where(improved, f_trial, f)

        best_i = int(np.argmin(f))
        best_val = float(f[best_i])
        history.append(dict(stage="de", gen=gen, best=best_val, median=float(np.median(f)), nfev=nfev))
        if callback is not None:
            callback(gen, best_val, _from_unit(U[best_i], lo, hi))

    order = np.argsort(f)
    return _from_unit(U[order], lo, hi), f[order], nfev, history


def batched_cmaes(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    x0: np.ndarray,
    *,
    sigma0: float = 0.12,
    popsize: int = 64,
    generations: int = 40,
    batch_size: int = 64,
    seed: int = 0,
    callback: Callable[[int, float, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, float, int, list[dict]]:
    """Full-covariance CMA-ES in normalized [0, 1]^D space evaluating each generation in one GPU batch."""
    lo, hi = bounds[:, 0], bounds[:, 1]
    d = len(lo)
    rng = np.random.default_rng(seed)

    mean = _to_unit(np.asarray(x0, dtype=np.float64), lo, hi).copy()
    sigma = float(sigma0)
    lam = max(popsize, 4 + int(3 * math.log(max(2, d))))
    mu = lam // 2
    raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w = raw_w / np.sum(raw_w)
    mueff = 1.0 / np.sum(w * w)

    cc = (4.0 + mueff / d) / (d + 4.0 + 2.0 * mueff / d)
    cs = (mueff + 2.0) / (d + mueff + 5.0)
    c1 = 2.0 / ((d + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((d + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (d + 1.0)) - 1.0) + cs
    chiN = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))

    pc = np.zeros(d)
    ps = np.zeros(d)
    C = np.eye(d)
    B = np.eye(d)
    D = np.ones(d)
    invsqrtC = np.eye(d)

    best_u = mean.copy()
    best_f = float(_eval_chunked(eval_batch_fn, _from_unit(mean[None, :], lo, hi), batch_size)[0])
    nfev = 1
    history = []

    for gen in range(1, generations + 1):
        Z = rng.standard_normal((lam, d))
        Y = (Z * D) @ B.T
        U = np.clip(mean + sigma * Y, 0.0, 1.0)
        U[0] = best_u

        f = _eval_chunked(eval_batch_fn, _from_unit(U, lo, hi), batch_size)
        nfev += lam

        order = np.argsort(f)
        if f[order[0]] < best_f:
            best_f = float(f[order[0]])
            best_u = U[order[0]].copy()

        U_sel = U[order[:mu]]
        mean_new = w @ U_sel
        y_w = (mean_new - mean) / max(sigma, 1e-12)
        mean = mean_new

        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ y_w)
        ps_norm = float(np.linalg.norm(ps))
        hsig = float(ps_norm / math.sqrt(1.0 - (1.0 - cs) ** (2 * gen)) < (1.4 + 2.0 / (d + 1.0)) * chiN)
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * y_w

        y_sel = (U_sel - (mean - sigma * y_w)) / max(sigma, 1e-12)
        rank_mu = (y_sel.T * w) @ y_sel
        C = (1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C) + cmu * rank_mu
        C = 0.5 * (C + C.T) + 1e-12 * np.eye(d)

        sigma = float(np.clip(sigma * math.exp((cs / damps) * (ps_norm / chiN - 1.0)), 1e-4, 0.5))

        eigvals, B = np.linalg.eigh(C)
        eigvals = np.maximum(eigvals, 1e-12)
        D = np.sqrt(eigvals)
        invsqrtC = (B / D) @ B.T

        history.append(dict(stage="cmaes", gen=gen, best=best_f, sigma=sigma, nfev=nfev))
        if callback is not None:
            callback(gen, best_f, _from_unit(best_u, lo, hi))
        if sigma < 3e-4:
            break

    return _from_unit(best_u, lo, hi), best_f, nfev, history


def run_gpu_global_fit(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    bounds: list[tuple[float, float]] | np.ndarray,
    *,
    x0: np.ndarray | None = None,
    sobol_samples: int = 512,
    de_popsize: int = 128,
    de_generations: int = 50,
    cma_popsize: int = 64,
    cma_generations: int = 40,
    cma_sigma0: float = 0.08,
    batch_size: int = 256,
    seed: int = 0,
    verbose: bool = True,
) -> GlobalFitResult:
    """Three-stage GPU-batched global optimizer: Sobol -> Batched DE -> Batched CMA-ES."""
    t0 = time.perf_counter()
    bnds = np.asarray(bounds, dtype=np.float64)
    total_nfev = 0
    history = []
    stats = {}

    t_s = time.perf_counter()
    X_init, f_init = sobol_explore(eval_batch_fn, bnds, sobol_samples, x0=x0, batch_size=batch_size, seed=seed)
    total_nfev += sobol_samples
    stats["sobol"] = dict(nfev=sobol_samples, best=float(f_init[0]), wall_s=round(time.perf_counter() - t_s, 3))
    if verbose:
        print(f"[jax_fit] sobol ({sobol_samples} evals, {stats['sobol']['wall_s']:.2f}s): best={f_init[0]:.3f}", flush=True)

    best_x, best_f = X_init[0].copy(), float(f_init[0])
    if de_generations > 0:
        t_de = time.perf_counter()
        X_de, f_de, nfev_de, h_de = batched_de(
            eval_batch_fn,
            bnds,
            init_pop=X_init[:de_popsize],
            init_f=f_init[:de_popsize],
            popsize=de_popsize,
            generations=de_generations,
            batch_size=min(batch_size, de_popsize),
            seed=seed + 101,
        )
        total_nfev += nfev_de
        history.extend(h_de)
        if f_de[0] < best_f:
            best_x, best_f = X_de[0].copy(), float(f_de[0])
        stats["de"] = dict(nfev=nfev_de, best=float(best_f), wall_s=round(time.perf_counter() - t_de, 3))
        if verbose:
            print(f"[jax_fit] de ({de_generations} gens, {nfev_de} evals, {stats['de']['wall_s']:.2f}s): best={best_f:.3f}", flush=True)

    if cma_generations > 0:
        t_cma = time.perf_counter()
        x_cma, f_cma, nfev_cma, h_cma = batched_cmaes(
            eval_batch_fn,
            bnds,
            best_x,
            sigma0=cma_sigma0,
            popsize=cma_popsize,
            generations=cma_generations,
            batch_size=min(batch_size, cma_popsize),
            seed=seed + 202,
        )
        total_nfev += nfev_cma
        history.extend(h_cma)
        if f_cma < best_f:
            best_x, best_f = x_cma.copy(), float(f_cma)
        stats["cmaes"] = dict(nfev=nfev_cma, best=float(best_f), wall_s=round(time.perf_counter() - t_cma, 3))
        if verbose:
            print(f"[jax_fit] cmaes ({len(h_cma)} gens, {nfev_cma} evals, {stats['cmaes']['wall_s']:.2f}s): best={best_f:.3f}", flush=True)

    return GlobalFitResult(
        x=best_x,
        fun=best_f,
        nfev=total_nfev,
        wall_s=round(time.perf_counter() - t0, 3),
        history=history,
        stage_stats=stats,
    )


def run_gradient_fit(
    loss_fn: Callable[[Any], jnp.ndarray],
    init_params: Any,
    *,
    steps: int = 400,
    lr: float = 0.03,
    grad_clip: float = 5.0,
    cosine_decay: bool = True,
    log_every: int = 50,
    label: str = "grad_fit",
) -> GradientFitResult:
    """JAX autodiff optimizer (Optax Adam + cosine schedule + grad norm clipping)."""
    t0 = time.perf_counter()
    schedule = optax.cosine_decay_schedule(lr, decay_steps=steps, alpha=0.05) if cosine_decay else lr
    tx = optax.chain(optax.clip_by_global_norm(grad_clip), optax.adam(schedule))
    params = init_params
    opt_state = tx.init(params)
    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    best_params = params
    best_val = float("inf")
    history = []

    for step in range(1, steps + 1):
        val, grads = val_and_grad(params)
        v_f = float(val)
        if math.isfinite(v_f) and v_f < best_val:
            best_val = v_f
            best_params = params
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        if step == 1 or step % log_every == 0 or step == steps:
            history.append((step, v_f))
            print(f"[{label}] step {step:4d}/{steps}: loss={v_f:.4f} (best={best_val:.4f})", flush=True)

    return GradientFitResult(
        params=best_params,
        fun=best_val,
        steps=steps,
        wall_s=round(time.perf_counter() - t0, 3),
        history=history,
    )
