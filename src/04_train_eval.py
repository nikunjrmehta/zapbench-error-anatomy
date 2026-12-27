# %% [markdown]
# Train + evaluate a queue of ZAPBench trace-forecasting runs (resumable).
# Usage (Spyder: run cell by cell, or from a shell):
#   python src/04_train_eval.py --queue baselines_short        # Linear/TSMixer, C=4
# Each run writes results/runs/<name>.npz (per-neuron test MAE[c, h, n]) and logs/<name>.log.

# %% imports
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import data, train as zt, constants

ROOT = data.ROOT
RUNS = os.path.join(ROOT, 'results', 'runs')
CK = os.path.join(ROOT, 'results', 'checkpoints')
LOGS = os.path.join(ROOT, 'logs')
for d in (RUNS, CK, LOGS): os.makedirs(d, exist_ok=True)

# %% covariate variants (all use the same official base model + a small additive head)
VARIANTS = {
    'base':   dict(),
    'S':      dict(stim=True),                                            # global stimulus offset
    'P':      dict(static=('pos',)),                                      # position -> additive offset
    'A':      dict(static=('stats',)),                                    # activity statistics -> additive offset
    'SxA':    dict(stim=True, interact=('stats',)),                       # stimulus response gated by activity stats
    'SxP':    dict(stim=True, interact=('pos',)),                         # stimulus response gated by position
    'ALL':    dict(stim=True, interact=('pos', 'stats'), static=('pos', 'stats')),
}

def make_spec(kind, ctx, seed, variant='base', region_model=False):
    name = f'{kind}_c{ctx}_{variant}' + ('_regions' if region_model else '') + f'_s{seed}'
    return zt.RunSpec(name=name, kind=kind, ctx=ctx, seed=seed, region_model=region_model, **VARIANTS[variant])

def queue(name):
    q = []
    if name == 'baselines_short':
        q += [make_spec('linear', 4, s) for s in range(3)]
        q += [make_spec('tsmixer', 4, s) for s in range(3)]
    elif name == 'linear_short':
        q += [make_spec('linear', 4, s) for s in range(3)]
    elif name == 'linear_long':
        q += [make_spec('linear', 256, s) for s in range(3)]
    elif name == 'linear_long_s0':
        q += [make_spec('linear', 256, 0)]
    elif name == 'linear_long_s12':
        q += [make_spec('linear', 256, s) for s in (1, 2)]
    elif name == 'tide_short':     # official TiDE (future stimulus covariates only), C=4, 3 seeds
        q += [make_spec('tide', 4, s) for s in range(3)]
    elif name == 'tide_long':      # C=256, 3 seeds (GPU)
        q += [make_spec('tide', 256, s) for s in range(3)]
    elif name == 'tsmixer_short':
        q += [make_spec('tsmixer', 4, s) for s in range(3)]
    elif name == 'tsmixer_long':   # GPU recommended; ~15 s/step on a 6-core CPU
        q += [make_spec('tsmixer', 256, s) for s in range(3)]
    elif name == 'interventions_linear_short':
        for v in ('S', 'P', 'A', 'SxA', 'SxP', 'ALL'):
            q += [make_spec('linear', 4, s, v) for s in range(3)]
    elif name == 'region_linear_short':
        q += [make_spec('linear', 4, s, 'base', region_model=True) for s in range(3)]
    elif name == 'region_tsmixer_short':
        q += [make_spec('tsmixer', 4, s, 'base', region_model=True) for s in range(3)]
    elif name == 'interventions_tsmixer_short':
        q += [make_spec('tsmixer', 4, s, 'ALL') for s in range(3)]
    elif name == 'interventions_tsmixer_long':   # long context combined with all covariates (about 1-1.5 h per seed on an A100)
        q += [make_spec('tsmixer', 256, s, 'ALL') for s in range(3)]
    else:
        raise ValueError(name)
    return q

# %% run one spec: train, then evaluate on the official test split
def run(spec, inp, log):
    res_path = os.path.join(RUNS, spec.name + '.npz')
    if os.path.exists(res_path):
        log(f'skip {spec.name} (done)'); return
    out_dir = os.path.join(CK, spec.name)
    info = zt.train(spec, inp, out_dir, log=log)
    predict, cols = zt.load_predictor(spec, inp, out_dir)
    t0 = time.time()
    r = zt.evaluate(predict, inp, spec.ctx, cols=cols, use_cov=spec.uses_cov, log=log, name=spec.name)
    per_neuron = r['per_neuron']
    np.savez_compressed(res_path, per_neuron=per_neuron, mae=r['mae'], n_windows=r['n_windows'],
                        hist=np.array(info['hist']), best_step=info['best_step'], steps=info['steps'],
                        n_params=info['n_params'], minutes=info['minutes'])
    log(f'[{spec.name}] eval {time.time()-t0:.0f}s; grand-average test MAE (8 train conds, mean over steps) '
        f'{r["mae"][list(constants.CONDITIONS_TRAIN)].mean():.5f}')

if __name__ == '__main__' or True:
    ap = argparse.ArgumentParser()
    ap.add_argument('--queue', default='linear_short')
    ap.add_argument('--seeds', default='', help='comma-separated seed filter, e.g. 0 or 0,1 (for SLURM job arrays)')
    ap.add_argument('--max-steps', type=int, default=0, help='override the safety cap on training steps (timing probes only)')
    ap.add_argument('--verbose', action='store_true', help='also print every validation line (step, train/val MAE, s/step) to stdout')
    args, _ = ap.parse_known_args()
    inp = zt.Inputs()
    specs = [s for qn in args.queue.split(',') for s in queue(qn)]
    if args.seeds:
        specs = [s for s in specs if s.seed in {int(x) for x in args.seeds.split(',')}]
    if args.max_steps:
        import dataclasses
        specs = [dataclasses.replace(s, max_steps=args.max_steps) for s in specs]
    for spec in specs:
        lf = open(os.path.join(LOGS, spec.name + '.log'), 'a')
        def log(msg, lf=lf):
            line = time.strftime('%H:%M:%S ') + str(msg)
            lf.write(line + '\n'); lf.flush()
            if ('eval' in str(msg) and 'grand' in str(msg)) or 'F=' in str(msg) or 'max_steps' in str(msg) or 'resumed' in str(msg) or (args.verbose and ' step ' in str(msg)):
                print(line, flush=True)   # keep stdout short; full log is in logs/<run>.log
        run(spec, inp, log)
