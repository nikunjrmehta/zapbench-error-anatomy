# %% [markdown]
# Reproduce the two naive ZAPBench baselines (Mean, Stimulus) with the official split/metric definitions.
# Mean: average of the last W inputs repeated 32 times. C=4: W=4. C=256: W=4 for steps 1-10, W=128 for steps 11-32.
# Stimulus: stimulus-evoked response covariate (gs://.../stimulus_evoked_response) over the forecast window.
# Outputs: results/naive_<name>.npz with per-neuron MAE[c, h, n] and official mae[c, h].

# %% imports
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import constants, data
from zb.evalutil import evaluate, H

ROOT = data.ROOT
OUT = os.path.join(ROOT, 'results', 'runs'); os.makedirs(OUT, exist_ok=True)

class Inp:  # minimal Inputs-like object for evaluate()
    def __init__(self):
        self.X = data.load_traces(); self.S = None

inp = Inp()

# %% mean baseline
def mean_predict(ctx):
    def predict(x, s, starts):
        if ctx == 4:
            m = x[:, -4:].mean(axis=1, keepdims=True)
            return np.repeat(m, H, axis=1)
        m4 = x[:, -4:].mean(axis=1, keepdims=True)
        m128 = x[:, -128:].mean(axis=1, keepdims=True)
        return np.concatenate([np.repeat(m4, 10, axis=1), np.repeat(m128, H - 10, axis=1)], axis=1)
    return predict

for ctx in (4, 256):
    t0 = time.time()
    r = evaluate(mean_predict(ctx), inp, ctx, name=f'mean_c{ctx}')
    np.savez_compressed(os.path.join(OUT, f'mean_c{ctx}.npz'), per_neuron=r['per_neuron'], mae=r['mae'], n_windows=r['n_windows'])
    print(f'mean ctx {ctx}: {time.time()-t0:.0f}s', flush=True)

# %% stimulus baseline (needs stimulus_evoked_response download)
ser_path = os.path.join(data.RAW, 'stimulus_evoked_response_f32.npy')
if os.path.exists(ser_path) and os.path.exists(os.path.join(data.RAW, 'ser_chunks_done.json')):
    import json
    if len(json.load(open(os.path.join(data.RAW, 'ser_chunks_done.json')))) == 2256:
        SER = np.load(ser_path, mmap_mode='r')
        for ctx in (4, 256):
            def stim_predict(x, s, starts, ctx=ctx):
                return np.stack([np.asarray(SER[st + ctx: st + ctx + H]) for st in starts])
            r = evaluate(stim_predict, inp, ctx, name=f'stimulus_c{ctx}')
            np.savez_compressed(os.path.join(OUT, f'stimulus_c{ctx}.npz'), per_neuron=r['per_neuron'], mae=r['mae'], n_windows=r['n_windows'])
else:
    print('stimulus_evoked_response not downloaded yet; skipping stimulus baseline')
