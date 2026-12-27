"""Numpy-only evaluation helpers (official test protocol)."""
import numpy as np
from zb import constants, data

H = constants.PREDICTION_WINDOW_LENGTH
BATCH = 8


def n_past(ctx):
    return min(ctx, 8)  # past stimulus covariates never reach beyond the context window


def cov_batch(inp, starts, ctx):
    """(B, n_past + 32, K) stimulus features around each window's forecast origin."""
    k = n_past(ctx)
    return np.stack([inp.S[s + ctx - k: s + ctx + H] for s in starts]).astype(np.float32)


def get_data(inp, starts, ctx, cols, use_cov):
    x, y = data.get_batch(inp.X, starts, ctx, cols)
    s = cov_batch(inp, starts, ctx) if use_cov else None
    return x, y, s


def evaluate(predict, inp, ctx: int, cols=None, use_cov=False, conds=None, log=print,
             batch=BATCH, name=''):
    """Official test protocol: all stride-1 windows of each condition's test split.

    predict(x, s, starts) -> (B, 32, F) numpy/jax array.
    Returns dict with mae[c, h] (official per-condition, per-step MAE averaged over windows and
    neurons) and per-neuron MAE[c, h, n] averaged over windows.
    """
    conds = list(range(len(constants.CONDITION_NAMES))) if conds is None else conds
    F = inp.X.shape[1] if cols is None else len(cols)
    per_neuron = np.zeros((len(constants.CONDITION_NAMES), H, F), np.float32)
    n_win = np.zeros(len(constants.CONDITION_NAMES), np.int64)
    for c in conds:
        starts = data.cond_window_starts(c, 'test', ctx)
        acc = np.zeros((H, F), np.float64)
        for i in range(0, len(starts), batch):
            sb = starts[i:i + batch]
            x, y, s = get_data(inp, sb, ctx, cols, use_cov)
            pred = np.asarray(predict(x, s, sb))
            acc += np.abs(pred - y).sum(axis=0)
        per_neuron[c] = (acc / len(starts)).astype(np.float32)
        n_win[c] = len(starts)
        log(f'[{name}] cond {c} {constants.CONDITION_NAMES[c]}: {len(starts)} windows, '
            f'MAE step1 {per_neuron[c, 0].mean():.5f} step32 {per_neuron[c, -1].mean():.5f}')
    return dict(per_neuron=per_neuron, n_windows=n_win, mae=per_neuron.mean(axis=2))


