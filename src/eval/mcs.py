from __future__ import annotations
import numpy as np
import pandas as pd
from src.eval.metrics import CYCLE_BLOCKS, loss_matrix


def _stationary_bootstrap_indices(
    n: int, n_boot: int, block: int, rng: np.random.Generator
) -> np.ndarray:
    p = 1.0 / max(block, 1)
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_boot)
    for t in range(1, n):
        restart = rng.random(n_boot) < p
        follow = (idx[:, t - 1] + 1) % n
        idx[:, t] = np.where(restart, rng.integers(0, n, size=n_boot), follow)
    return idx


def mcs(
    losses: pd.DataFrame,
    alpha: float = 0.1,
    B: int = 5000,
    block: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    losses = losses.dropna(how="any")
    models = list(losses.columns)
    if len(models) < 2 or len(losses) < 10:
        return pd.DataFrame(
            {
                "model": models,
                "avg_loss": [float(losses[m].mean()) for m in models],
                "eliminated_at": [np.nan] * len(models),
                "mcs_pvalue": [1.0] * len(models),
                "in_mcs": [True] * len(models),
            }
        )
    values = losses.to_numpy(dtype=float)
    n = len(values)
    rng = np.random.default_rng(seed)
    boot_idx = _stationary_bootstrap_indices(n, B, block, rng)
    boot_means = values[boot_idx].mean(axis=1)
    sample_means = values.mean(axis=0)
    alive = list(range(len(models)))
    pvalues: dict[int, float] = {}
    order: dict[int, int] = {}
    running_max = 0.0
    for step in range(len(models) - 1):
        sub_sample = sample_means[alive]
        sub_boot = boot_means[:, alive]
        centred = sub_boot - sub_sample
        d_sample = sub_sample[:, None] - sub_sample[None, :]
        d_boot = centred[:, :, None] - centred[:, None, :]
        sd = d_boot.std(axis=0, ddof=0)
        np.fill_diagonal(sd, np.inf)
        sd[sd <= 0] = np.inf
        t_sample = np.abs(d_sample) / sd
        t_boot = np.abs(d_boot) / sd[None, :, :]
        tr_sample = float(t_sample.max())
        tr_boot = t_boot.reshape(t_boot.shape[0], -1).max(axis=1)
        pvalue = float(np.mean(tr_boot >= tr_sample))
        running_max = max(running_max, pvalue)
        t_signed = d_sample / sd
        worst_local = int(np.argmax(t_signed.max(axis=1)))
        worst = alive[worst_local]
        pvalues[worst] = running_max
        order[worst] = step
        alive.remove(worst)
    survivor = alive[0]
    pvalues[survivor] = 1.0
    order[survivor] = len(models) - 1
    out = pd.DataFrame(
        {
            "model": models,
            "avg_loss": sample_means,
            "eliminated_at": [order[i] for i in range(len(models))],
            "mcs_pvalue": [pvalues[i] for i in range(len(models))],
        }
    )
    out["in_mcs"] = out["mcs_pvalue"] > alpha
    return out.sort_values("avg_loss").reset_index(drop=True)


def mcs_table(
    preds: pd.DataFrame,
    target: pd.Series,
    alpha: float = 0.1,
    B: int = 5000,
    block: int = 24,
    loss: str = "squared",
    calendar: pd.DataFrame | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    frames = []
    for name in [None, *CYCLE_BLOCKS]:
        losses = loss_matrix(preds, target, loss=loss, block=name, calendar=calendar)
        if losses.empty:
            continue
        result = mcs(losses, alpha=alpha, B=B, block=block, seed=seed)
        result.insert(0, "block", name or "all")
        frames.append(result)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
