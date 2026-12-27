"""Official reported results (gs://zapbench-release/dataframes/20250131/combined.json) and helpers."""
import io, json, os
import numpy as np
import pandas as pd
from zb import constants, data

NAMES = list(constants.CONDITION_NAMES)
TRAIN_IDX = list(constants.CONDITIONS_TRAIN)      # grand average excludes the held-out condition
HOLD_IDX = list(constants.CONDITIONS_HOLDOUT)
STEPS_REPORTED = (1, 4, 8, 16, 32)                # the horizons shown in the paper's Fig. 4


def load_reference():
    p = os.path.join(data.REF, 'dataframes', '20250131', 'combined.json')
    return pd.read_json(io.StringIO(json.load(open(p))))


def ref_array(df, method, context, xid=None):
    """(9, 32) array of reported MAE (condition x steps ahead) for one run (xid) or method/context."""
    d = df[(df.method == method) & (df.context == context)]
    if xid is not None:
        d = d[d.xid == xid]
    out = np.full((9, 32), np.nan)
    for r in d.itertuples():
        out[NAMES.index(r.condition), r.steps_ahead - 1] = r.MAE
    return out


def ref_runs(df, method, context):
    """List of (9, 32) arrays, one per reported seed (xid)."""
    xs = sorted(df[(df.method == method) & (df.context == context)].xid.unique())
    if method == 'mean' and context == 256:   # two xids are complementary step ranges (W=4: 1-10, W=128: 11-32)
        a = ref_array(df, method, context)
        return [a]
    return [ref_array(df, method, context, x) for x in xs]


def summarize(a):
    """Scalar summaries of a (9, 32) MAE array."""
    g = a[TRAIN_IDX].mean(axis=0)            # grand average over the 8 non-held-out conditions, per step
    h = a[HOLD_IDX].mean(axis=0)             # held-out condition (taxis), per step
    out = {}
    for s in STEPS_REPORTED:
        out[f'grand_step{s}'] = g[s - 1]
    out['grand_mean32'] = g.mean()
    for s in STEPS_REPORTED:
        out[f'holdout_step{s}'] = h[s - 1]
    out['holdout_mean32'] = h.mean()
    return out
