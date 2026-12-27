"""Data access, official splits and window construction (trace data only)."""
import os
import numpy as np
from zb import constants, splits

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = os.environ.get('ZB_DATA_DIR') or os.path.join(ROOT, 'data', 'raw')   # ZB_DATA_DIR: keep the 2.3 GB traces on fast local disk (Colab)
REF = os.path.join(ROOT, 'data', 'reference')
H = constants.PREDICTION_WINDOW_LENGTH  # 32


def load_traces(name='traces_f32.npy'):
    """Memory-mapped (7879, 71721) float32 time x neuron matrix."""
    return np.load(os.path.join(RAW, name), mmap_mode='r')


def split_name(cond, split):
    """Official split names: 'test' becomes 'test_holdout' for the held-out condition."""
    if split == 'test' and cond in constants.CONDITIONS_HOLDOUT:
        return 'test_holdout'
    return split


def cond_window_starts(cond, split, ctx):
    """Absolute time index of the first input step of every window (stride 1).

    Mirrors zapbench.ts_forecasting.configs.common.get_infer_sets / TensorStoreTimeSeries:
    window w uses inputs [s, s+ctx) and targets [s+ctx, s+ctx+32).
    """
    lo, hi = splits.adjust_condition_bounds_for_split(
        split_name(cond, split), *splits.get_condition_bounds(cond), num_timesteps_context=ctx)
    n = splits.get_num_windows(lo, hi, ctx)
    return lo + np.arange(n, dtype=np.int64)


def windows(conds, split, ctx):
    """Concatenate windows over conditions. Returns (starts, cond_ids)."""
    s, c = [], []
    for k in conds:
        w = cond_window_starts(k, split, ctx)
        s.append(w); c.append(np.full(len(w), k, dtype=np.int16))
    return np.concatenate(s), np.concatenate(c)


def get_batch(X, starts, ctx, cols=None):
    """Inputs (B, ctx, F) and targets (B, 32, F) as float32 numpy arrays."""
    xs, ys = [], []
    for s in starts:
        blk = X[s:s + ctx + H] if cols is None else X[s:s + ctx + H][:, cols]
        blk = np.asarray(blk)
        xs.append(blk[:ctx]); ys.append(blk[ctx:])
    return np.stack(xs), np.stack(ys)


def covariate_batch(S, starts, ctx, n_past=8):
    """Stimulus features: past n_past steps (ending at last input step) and the 32 future steps.

    S: (7879, K) stimulus features. Returns (B, n_past + 32, K).
    """
    out = []
    for s in starts:
        t_last = s + ctx  # first target step index
        out.append(S[t_last - n_past:t_last + H])
    return np.stack(out)
