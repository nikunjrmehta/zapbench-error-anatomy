# %% [markdown]
# Phase 5 - why do the worst 5% of neurons fail?  Three post-hoc tests on saved models (no new model family, no new training).
# Test 1  shared error mode : do the test residuals of the worst 5% share a few common directions (an unmodeled common drive)?
# Test 2  residual predictability : can the residuals of the worst 5% be predicted from (a) the population state (top-10 principal
#         components of all neurons, fitted on the train split) or (b) the stimulus, with block-wise cross-validation?
# Test 3  noise headroom : is the step-1 error of the worst 5% close to a local-roughness noise proxy?
# Test 2b (post hoc, added after the pre-specified blocked cross-validation of Test 2 proved uninformative: held-out R2 below that of a shuffled-feature
#         control because the test windows come from only 8 short condition segments) : fit the same ridge models on residuals of train-split windows
#         (every 3rd window) and evaluate on the test-split residuals.
# Controls: amplitude-matched neurons (the other neurons of the top activity-SD decile) and random neurons.
# Pre-specified analysis choices (fixed before the first run): K=10 PCs, ridge penalty 100 on standardized features (10 and 1000 as
# sensitivity), 10 contiguous cross-validation blocks with a 40-window guard band, horizons 1, 8 and 32, 20 draws of 800 neurons.
# Usage:  python src/13_failure_tests.py --model linear_c4_base --seeds 0,1,2      (run order: stage pcs, resid, tests, transfer; --stage all does all)
# Inputs: results/runs/*.npz, results/checkpoints/<run>/best_params.msgpack, data/raw (traces, stimulus features, centroids)
# Outputs: results/failure/*.csv  (figure: src/13b_failure_figure.py)

# %% imports
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import constants, data, evalutil, refcompare as rc

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='linear_c4_base', help='run-name prefix; runs are <prefix>_s<seed> (base models only)')
ap.add_argument('--seeds', default='0,1,2')
ap.add_argument('--stage', default='all', help='pcs | resid | tests | all')
args, _ = ap.parse_known_args()

ROOT = data.ROOT; RUNS = os.path.join(ROOT, 'results', 'runs'); CK = os.path.join(ROOT, 'results', 'checkpoints')
OUT = os.path.join(ROOT, 'results', 'failure'); os.makedirs(OUT, exist_ok=True)
TR, H = rc.TRAIN_IDX, constants.PREDICTION_WINDOW_LENGTH
KPC, HS, LAMBDA, LAMS = 10, [0, 7, 31], 100.0, (10.0, 100.0, 1000.0)
N_DRAW, N_SUB, N_FOLD, GUARD = 20, 800, 10, 40
SEEDS = [int(s) for s in args.seeds.split(',')]
kind, cstr, variant = args.model.split('_'); CTX = int(cstr[1:]); assert variant == 'base'
STATS = pd.read_csv(os.path.join(data.RAW, 'derived', 'stats_raw.csv'))
F = len(STATS)

# %% stage pcs: population principal components (randomized SVD over row blocks of the train split; cached)
PC_FILE = os.path.join(OUT, 'population_pcs_K10.npz')

def build_population_pcs():
    X = data.load_traces(); T = X.shape[0]
    rows = np.zeros(T, bool)
    for c in TR:
        st = data.cond_window_starts(c, 'train', 4); rows[st.min(): st.max() + 4 + H] = True
    idx = np.flatnonzero(rows); n = len(idx)
    def blocks(bs=200):
        for i in range(0, n, bs):
            r = idx[i:i + bs]; yield r, np.asarray(X[r[0]: r[-1] + 1])[r - r[0]]
    mu = np.zeros(F, np.float64); ss = 0.0
    for r, xb in blocks(): mu += xb.sum(0, dtype=np.float64); ss += float((xb.astype(np.float64) ** 2).sum())
    mu /= n; tot = ss - n * float((mu ** 2).sum()); mu = mu.astype(np.float32)
    rng = np.random.default_rng(0); L = KPC + 10
    def AO(M):
        out = np.empty((n, M.shape[1]), np.float32); pos = 0
        for r, xb in blocks(): out[pos:pos + len(r)] = (xb - mu) @ M; pos += len(r)
        return out
    def AtQ(Q):
        out = np.zeros((F, Q.shape[1]), np.float32); pos = 0
        for r, xb in blocks(): out += (xb - mu).T @ Q[pos:pos + len(r)]; pos += len(r)
        return out
    Y = AO(rng.standard_normal((F, L)).astype(np.float32))
    for _ in range(2):
        Q, _r = np.linalg.qr(Y); Q2, _r = np.linalg.qr(AtQ(Q)); Y = AO(Q2)
    Q, _r = np.linalg.qr(Y)
    _u, s, Vt = np.linalg.svd(AtQ(Q).T, full_matrices=False)
    U = Vt[:KPC].T.astype(np.float32); s = s[:KPC]
    Z = np.empty((T, KPC), np.float32)
    for i in range(0, T, 200): Z[i:i + 200] = (np.asarray(X[i:i + 200]) - mu) @ U
    np.savez_compressed(PC_FILE, Z=Z, evr=(s ** 2 / tot).astype(np.float32), n_train_rows=n)
    print(f'population PCs: {n} train rows; variance explained by the {KPC} PCs: ' + ' '.join(f'{v:.3f}' for v in s ** 2 / tot))

if args.stage in ('pcs', 'all') and not os.path.exists(PC_FILE):
    t0 = time.time(); build_population_pcs(); print(f'pcs done in {time.time()-t0:.0f}s')

# %% groups: worst 5% (W), amplitude-matched neurons (M), random neurons (R)
def error_per_neuron():
    fs = [os.path.join(RUNS, f'{args.model}_s{s}.npz') for s in range(3) if os.path.exists(os.path.join(RUNS, f'{args.model}_s{s}.npz'))]
    return np.mean([np.load(f)['per_neuron'][TR].mean(axis=(0, 1)) for f in fs], axis=0), len(fs)

e_mean, n_seed_files = error_per_neuron()
sd = STATS['std'].to_numpy()
W = e_mean >= np.quantile(e_mean, 0.95)
M = (sd >= np.quantile(sd, 0.90)) & ~W
rng0 = np.random.default_rng(1)
R = np.zeros(F, bool); R[rng0.choice(np.flatnonzero(~W), W.sum(), replace=False)] = True
GROUPS = {'worst 5%': W, 'top-SD decile, not worst': M, 'random': R}
print(f'{args.model}: seed files {n_seed_files}; worst5 {W.sum()}, matched {M.sum()}, random {R.sum()}; share of worst in top-SD decile {(W & (sd >= np.quantile(sd, 0.9))).sum() / W.sum():.2f}')
SEL = np.flatnonzero(W | M | R)                       # neurons whose residuals are kept
POS = {k: np.flatnonzero(m[SEL]) for k, m in GROUPS.items()}   # columns of the residual array that belong to each group

# %% stage resid: re-run inference from the saved checkpoints and keep residuals (prediction - truth) at steps 1, 8, 32
def collect(seed):
    import zb.train as zt
    out = os.path.join(OUT, f'residuals_{args.model}_s{seed}.npz')
    if os.path.exists(out): print('skip', out); return
    spec = zt.RunSpec(name=f'{args.model}_s{seed}', kind=kind, ctx=CTX, seed=seed)
    inp = zt.Inputs()
    predict, cols = zt.load_predictor(spec, inp, os.path.join(CK, spec.name))
    starts, conds = data.windows(TR, 'test', CTX)
    res = np.zeros((len(starts), len(HS), len(SEL)), np.float16)
    err = np.zeros((H, F), np.float64)
    pos = 0; B = evalutil.BATCH; t0 = time.time()
    for c in TR:
        sc = data.cond_window_starts(c, 'test', CTX); acc = np.zeros((H, F), np.float64)
        for i in range(0, len(sc), B):
            sb = sc[i:i + B]
            x, y, s = evalutil.get_data(inp, sb, CTX, None, spec.uses_cov)
            r = np.asarray(predict(x, s, sb)) - y
            acc += np.abs(r).sum(0); res[pos:pos + len(sb)] = r[:, HS][:, :, SEL].astype(np.float16); pos += len(sb)
        err += acc / len(sc) / len(TR)
        print(f'  seed {seed} cond {c}: {len(sc)} windows, {time.time()-t0:.0f}s', flush=True)
    saved = np.load(os.path.join(RUNS, f'{args.model}_s{seed}.npz'))['per_neuron'][TR].mean(0)   # (32, F)
    maxdiff = float(np.abs(err - saved).max())
    print(f'  seed {seed}: max |recomputed - saved per-neuron MAE| = {maxdiff:.2e} (must be ~1e-7)')
    assert maxdiff < 1e-5, 'inference does not reproduce the saved per-neuron errors'
    np.savez_compressed(out, res=res, sel=SEL, starts=starts, conds=conds, hs=HS, maxdiff=maxdiff)

if args.stage in ('resid', 'all'):
    for s in SEEDS: collect(s)

# %% tests
def zscore(a): return (a - a.mean(0)) / (a.std(0) + 1e-12)

def shared_mode(Rm, conds, seed, rows):
    """Test 1: eigen-structure and mean pairwise correlation of per-neuron standardized residuals."""
    cen = np.load(os.path.join(data.RAW, 'derived', 'centroids.npy'))
    bins = np.array([0, 25, 50, 100, 200, 1e9])
    rng = np.random.default_rng(10 + seed)
    dem = Rm.copy()
    for c in np.unique(conds): dem[conds == c] -= dem[conds == c].mean(0)      # remove per-condition mean (within-condition fluctuations only)
    dist_rows = []
    for hi, h in enumerate(HS):
        for variant, A in (('raw', Rm), ('condition-demeaned', dem)):
            for g, pos in POS.items():
                vals = []; dc = np.zeros((len(bins) - 1, N_DRAW)); 
                for d in range(N_DRAW):
                    pick = rng.choice(pos, N_SUB, replace=False)
                    Zm = zscore(A[:, hi, pick].astype(np.float32)); C = Zm.T @ Zm / len(Zm)
                    ev = np.linalg.eigvalsh(C)
                    vals.append((ev[-1] / N_SUB, ev[-5:].sum() / N_SUB, (C.sum() - N_SUB) / (N_SUB * (N_SUB - 1))))
                    if hi == len(HS) - 1 and variant == 'raw':
                        xyz = cen[SEL[pick]]; D = np.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(-1)); iu = np.triu_indices(N_SUB, 1)
                        b = np.digitize(D[iu], bins) - 1
                        for k in range(len(bins) - 1): dc[k, d] = C[iu][b == k].mean() if (b == k).any() else np.nan
                v = np.array(vals)
                rows['shared'].append(dict(seed=seed, step=h + 1, residuals=variant, group=g, top1_share=v[:, 0].mean(), top1_sd=v[:, 0].std(),
                                           top5_share=v[:, 1].mean(), top5_sd=v[:, 1].std(), mean_pair_corr=v[:, 2].mean(), mean_pair_corr_sd=v[:, 2].std()))
                if hi == len(HS) - 1 and variant == 'raw':
                    for k in range(len(bins) - 1):
                        rows['dist'].append(dict(seed=seed, group=g, dist_lo=bins[k], dist_hi=bins[k + 1], mean_pair_corr=np.nanmean(dc[k])))

def ridge_cv(Xf, Y, lam):
    """Block cross-validation; returns pooled held-out R2 per neuron (relative to the training-fold mean)."""
    n = len(Xf); edges = np.linspace(0, n, N_FOLD + 1).astype(int); sse = np.zeros(Y.shape[1]); sst = np.zeros(Y.shape[1])
    for f in range(N_FOLD):
        te = np.arange(edges[f], edges[f + 1]); keep = np.ones(n, bool); keep[max(0, te[0] - GUARD): te[-1] + GUARD + 1] = False
        mu, sg = Xf[keep].mean(0), Xf[keep].std(0) + 1e-8
        A = (Xf[keep] - mu) / sg; B = (Xf[te] - mu) / sg; ym = Y[keep].mean(0)
        beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Y[keep] - ym))
        sse += ((Y[te] - ym - B @ beta) ** 2).sum(0); sst += ((Y[te] - ym) ** 2).sum(0)
    return 1 - sse / sst

def predictability(Rm, starts, seed, rows):
    """Test 2: how much of the residual is predictable from the population state, the stimulus, or both."""
    Z = np.load(PC_FILE)['Z']; S = np.load(os.path.join(data.RAW, 'stimuli_features.npy')).astype(np.float32)
    pop = np.c_[Z[starts + CTX - 1], np.stack([Z[s:s + CTX].mean(0) for s in starts])]
    rng = np.random.default_rng(20 + seed); perm = rng.permutation(len(starts))
    for hi, h in enumerate(HS):
        stim = np.c_[S[starts + CTX - 1], S[starts + CTX + h]]
        sets = {'population state': pop, 'stimulus': stim, 'both': np.c_[pop, stim], 'population state (shuffled windows)': pop[perm]}
        for g, pos in POS.items():
            Y = Rm[:, hi, pos].astype(np.float32); Y = Y / (Y.std(0) + 1e-12)
            for fname, Xf in sets.items():
                for lam in LAMS:
                    r2 = ridge_cv(Xf, Y, lam)
                    rows['pred'].append(dict(seed=seed, step=h + 1, group=g, features=fname, ridge_lambda=lam, mean_r2=r2.mean(), median_r2=np.median(r2),
                                             frac_r2_gt_0p02=(r2 > 0.02).mean(), n_neurons=len(pos)))

def noise_proxy():
    """Test 3: local roughness proxy (mean |x(t+1) - (x(t)+x(t+2))/2| over the test windows) and step-1 error relative to it."""
    X = data.load_traces(); starts, _ = data.windows(TR, 'test', CTX)
    t = np.unique(np.concatenate([np.arange(s, s + CTX + H) for s in starts])); ok = np.isin(t + 2, t) & np.isin(t + 1, t)
    t = t[ok]; acc = np.zeros(F, np.float64)
    for i in range(0, len(t), 200):
        tt = t[i:i + 200]; a = np.asarray(X[tt[0]: tt[-1] + 3])
        acc += np.abs(a[tt - tt[0] + 1] - 0.5 * (a[tt - tt[0]] + a[tt - tt[0] + 2])).sum(0)
    return acc / len(t)

if args.stage in ('tests', 'all'):
    rows = {'shared': [], 'dist': [], 'pred': []}
    for s in SEEDS:
        z = np.load(os.path.join(OUT, f'residuals_{args.model}_s{s}.npz')); assert np.array_equal(z['sel'], SEL), 'neuron selection changed since residuals were saved'
        Rm = z['res']; print(f'seed {s}: shared-mode test', flush=True); shared_mode(Rm, z['conds'], s, rows)
        print(f'seed {s}: predictability test', flush=True); predictability(Rm, z['starts'], s, rows)
    pd.DataFrame(rows['shared']).to_csv(os.path.join(OUT, f'shared_error_mode_{args.model}.csv'), index=False, float_format='%.5f')
    pd.DataFrame(rows['dist']).to_csv(os.path.join(OUT, f'residual_correlation_vs_distance_{args.model}.csv'), index=False, float_format='%.5f')
    pd.DataFrame(rows['pred']).to_csv(os.path.join(OUT, f'residual_predictability_{args.model}.csv'), index=False, float_format='%.5f')
    fl = noise_proxy()
    per = [np.load(os.path.join(RUNS, f'{args.model}_s{s}.npz'))['per_neuron'][TR].mean(0) for s in range(3) if os.path.exists(os.path.join(RUNS, f'{args.model}_s{s}.npz'))]
    st1 = np.mean(per, axis=0)[0]; st32 = np.mean(per, axis=0)[-1]
    nf = []
    for g, m in GROUPS.items():
        nf.append(dict(group=g, n=int(m.sum()), median_step1_mae=np.median(st1[m]), median_noise_proxy=np.median(fl[m]), median_ratio_step1_over_proxy=np.median(st1[m] / fl[m]),
                       median_ratio_step32_over_step1=np.median(st32[m] / st1[m])))
    pd.DataFrame(nf).to_csv(os.path.join(OUT, f'noise_headroom_{args.model}.csv'), index=False, float_format='%.5f')
    print(pd.DataFrame(nf).to_string(index=False))
    print('done:', args.model)


# %% Test 2b (post hoc): train-split residuals -> test-split residuals
TRAIN_STRIDE = 3

def collect_train(seed):
    import zb.train as zt
    out = os.path.join(OUT, f'residuals_train_{args.model}_s{seed}.npz')
    if os.path.exists(out): print('skip', out); return
    spec = zt.RunSpec(name=f'{args.model}_s{seed}', kind=kind, ctx=CTX, seed=seed)
    inp = zt.Inputs(); predict, cols = zt.load_predictor(spec, inp, os.path.join(CK, spec.name))
    starts, conds = data.windows(TR, 'train', CTX); keep = np.arange(0, len(starts), TRAIN_STRIDE); starts, conds = starts[keep], conds[keep]
    res = np.zeros((len(starts), len(HS), len(SEL)), np.float16); B = evalutil.BATCH; t0 = time.time()
    for i in range(0, len(starts), B):
        sb = starts[i:i + B]; x, y, s = evalutil.get_data(inp, sb, CTX, None, spec.uses_cov)
        res[i:i + len(sb)] = (np.asarray(predict(x, s, sb)) - y)[:, HS][:, :, SEL].astype(np.float16)
        if (i // B) % 40 == 0: print(f'  seed {seed} train windows {i}/{len(starts)}, {time.time()-t0:.0f}s', flush=True)
    np.savez_compressed(out, res=res, sel=SEL, starts=starts, conds=conds, hs=HS)

def features(starts, h):
    Z = np.load(PC_FILE)['Z']; S = np.load(os.path.join(data.RAW, 'stimuli_features.npy')).astype(np.float32)
    pop = np.c_[Z[starts + CTX - 1], np.stack([Z[s:s + CTX].mean(0) for s in starts])]
    return {'population state': pop, 'stimulus': np.c_[S[starts + CTX - 1], S[starts + CTX + h]], 'both': np.c_[pop, np.c_[S[starts + CTX - 1], S[starts + CTX + h]]]}

def transfer(seed, rows):
    ztr = np.load(os.path.join(OUT, f'residuals_train_{args.model}_s{seed}.npz')); zte = np.load(os.path.join(OUT, f'residuals_{args.model}_s{seed}.npz'))
    assert np.array_equal(ztr['sel'], SEL) and np.array_equal(zte['sel'], SEL)
    rng = np.random.default_rng(30 + seed)
    for hi, h in enumerate(HS):
        Ftr, Fte = features(ztr['starts'], h), features(zte['starts'], h)
        Ftr['population state (shuffled train windows)'] = Ftr['population state'][rng.permutation(len(ztr['starts']))]; Fte['population state (shuffled train windows)'] = Fte['population state']
        for g, pos in POS.items():
            Ytr, Yte = ztr['res'][:, hi, pos].astype(np.float32), zte['res'][:, hi, pos].astype(np.float32); ym = Ytr.mean(0)
            sst = ((Yte - ym) ** 2).sum(0)
            for fname in Ftr:
                mu, sg = Ftr[fname].mean(0), Ftr[fname].std(0) + 1e-8; A, B = (Ftr[fname] - mu) / sg, (Fte[fname] - mu) / sg
                for lam in LAMS:
                    beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Ytr - ym))
                    r2 = 1 - ((Yte - ym - B @ beta) ** 2).sum(0) / sst
                    rows.append(dict(seed=seed, step=h + 1, group=g, features=fname, ridge_lambda=lam, mean_r2=r2.mean(), median_r2=np.median(r2),
                                     frac_r2_gt_0p02=(r2 > 0.02).mean(), n_neurons=len(pos), n_train_windows=len(ztr['starts']), n_test_windows=len(zte['starts'])))

if args.stage in ('transfer', 'all'):
    rows_t = []
    for s_ in SEEDS:
        collect_train(s_); print(f'seed {s_}: transfer test', flush=True); transfer(s_, rows_t)
    pd.DataFrame(rows_t).to_csv(os.path.join(OUT, f'residual_predictability_transfer_{args.model}.csv'), index=False, float_format='%.5f')
    print('transfer done:', args.model)
