# %% [markdown]
# Phase 6 - do the findings generalize across three model families (Linear, TSMixer, TiDE) at short (C=4) and long (C=256) context?
# Inputs: results/runs/*.npz (per-neuron test MAE) and data/raw/derived/stats_raw.csv (train-split neuron statistics).
# Outputs: results/families/*.csv and figures/fig11_model_families.png. Works with any number of seeds per model (n is reported);
# SD over seeds is NaN when a model has a single seed. TiDE is the official configuration (future stimulus covariates only).
# Usage: python src/17_model_families.py

# %% imports and style
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats as sst
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import data, refcompare as rc

ROOT = data.ROOT; RUNS = os.path.join(ROOT, 'results', 'runs')
OUT = os.path.join(ROOT, 'results', 'families'); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(ROOT, 'figures'); os.makedirs(FIG, exist_ok=True)
NAMES, TR, HO = rc.NAMES, rc.TRAIN_IDX, rc.HOLD_IDX
mpl.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'figure.dpi': 150,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.6})
FAM = ['Linear', 'TSMixer', 'TiDE']; CTX = [4, 256]
FCOL = {'Linear': '#56B4E9', 'TSMixer': '#E69F00', 'TiDE': '#CC79A7'}
LAB = lambda f, c: f'{f} C={c}'
PAT = {LAB(f, c): f'{f.lower()}_c{c}_base_s*.npz' for f in FAM for c in CTX}

# %% reductions per model: neuron error by step (mean over the 8 training conditions) and per-condition curves
E, C = {}, {}
for lab, pat in PAT.items():
    fs = sorted(glob.glob(os.path.join(RUNS, pat)))
    if not fs: continue
    es, cs = [], []
    for f in fs:
        a = np.load(f)['per_neuron']; es.append(a[TR].mean(0)); cs.append(a.mean(-1)); del a
    E[lab], C[lab] = np.stack(es), np.stack(cs)
    print(lab, len(fs), 'seeds')
F = next(iter(E.values())).shape[-1]
st = pd.read_csv(os.path.join(data.RAW, 'derived', 'stats_raw.csv'))
sl = st['stim_locking'].to_numpy()
dec = np.minimum((pd.Series(sl).rank(method='first') - 1) * 10 // F, 9).astype(int).to_numpy()   # stimulus-locking decile 0..9
sd_ = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else np.nan

# %% table 1: grand-average and held-out MAE by model
rows = []
for lab in E:
    g = C[lab][:, TR].mean(axis=(1, 2)); h = C[lab][:, HO[0]].mean(-1)
    fam, ctx = lab.split(' C=')[0], int(lab.split('C=')[1])
    ref = None
    row = dict(model=lab, n_seeds=len(g), grand_mean_mae=g.mean(), grand_sd=sd_(g), holdout_taxis_mae=h.mean(), holdout_sd=sd_(h), holdout_min=h.min(), holdout_max=h.max())
    rows.append(row)
T1 = pd.DataFrame(rows)
for ctx in CTX:
    b = T1.set_index('model').loc[LAB('TSMixer', ctx), 'grand_mean_mae'] if LAB('TSMixer', ctx) in E else np.nan
    T1.loc[T1.model.str.endswith(f'C={ctx}'), 'pct_vs_tsmixer_same_context'] = 100 * (T1.grand_mean_mae / b - 1)
T1.to_csv(os.path.join(OUT, 'model_families_grand_mae.csv'), index=False, float_format='%.8f')
print(T1.round(5).to_string(index=False))

# %% context gain (C=256 vs C=4) by family: overall, by horizon, by stimulus-locking decile, by condition (seed-paired where both have the seed)
def pct(a, b): return 100 * (a / b - 1)
CG = []
for f in FAM:
    a4, a256 = LAB(f, 4), LAB(f, 256)
    if a4 not in E or a256 not in E: continue
    n = min(len(E[a4]), len(E[a256]))
    def add(scope, v):  # v: (n,) per-seed percent changes
        CG.append(dict(family=f, scope=scope, pct_change=np.mean(v), sd_over_seeds=sd_(v), n_pairs=n))
    add('grand average', pct(C[a256][:n][:, TR].mean(axis=(1, 2)), C[a4][:n][:, TR].mean(axis=(1, 2))))
    for h in (1, 32): add(f'step {h}', pct(E[a256][:n, h - 1].mean(-1), E[a4][:n, h - 1].mean(-1)))
    for k in range(10): add(f'stim-locking decile {k + 1}', pct(E[a256][:n].mean(1)[:, dec == k].mean(-1), E[a4][:n].mean(1)[:, dec == k].mean(-1)))
    for c in range(9): add(f'condition {NAMES[c]}', pct(C[a256][:n, c].mean(-1), C[a4][:n, c].mean(-1)))
CG = pd.DataFrame(CG); CG.to_csv(os.path.join(OUT, 'context_gain_by_family.csv'), index=False, float_format='%.8f')

# %% same-context comparison TiDE (future stimulus covariates) versus TSMixer, by condition and decile
VS = []
for ctx in CTX:
    t, m = LAB('TiDE', ctx), LAB('TSMixer', ctx)
    if t not in E or m not in E: continue
    VS.append(dict(context=ctx, scope='grand average', pct_tide_vs_tsmixer=pct(C[t][:, TR].mean(), C[m][:, TR].mean())))
    for c in range(9): VS.append(dict(context=ctx, scope=f'condition {NAMES[c]}', pct_tide_vs_tsmixer=pct(C[t][:, c].mean(), C[m][:, c].mean())))
    for k in range(10): VS.append(dict(context=ctx, scope=f'stim-locking decile {k + 1}', pct_tide_vs_tsmixer=pct(E[t].mean((0, 1))[dec == k].mean(), E[m].mean((0, 1))[dec == k].mean())))
pd.DataFrame(VS).to_csv(os.path.join(OUT, 'tide_vs_tsmixer_same_context.csv'), index=False, float_format='%.8f')

# %% worst-5% anatomy per model and overlap between models
w5 = {lab: (lambda e: e >= np.quantile(e, 0.95))(E[lab].mean(axis=(0, 1))) for lab in E}
an = []
for lab, w in w5.items():
    row = dict(model=lab, n_seeds=len(E[lab]), share_of_total_error=E[lab].mean((0, 1))[w].sum() / E[lab].mean((0, 1)).sum())
    for s in ('std', 'tau', 'stim_locking', 'roughness'): row[f'{s}_ratio_worst_over_rest'] = np.median(st[s].to_numpy()[w]) / np.median(st[s].to_numpy()[~w])
    an.append(row)
pd.DataFrame(an).to_csv(os.path.join(OUT, 'worst5_anatomy_by_family.csv'), index=False, float_format='%.8f')
labs = list(E); J = pd.DataFrame([[(w5[a] & w5[b]).sum() / (w5[a] | w5[b]).sum() for b in labs] for a in labs], index=labs, columns=labs)
J.to_csv(os.path.join(OUT, 'worst5_jaccard_all_models.csv'), float_format='%.8f')

# %% per-neuron context gain agreement between families
g = {f: 1 - E[LAB(f, 256)].mean((0, 1)) / E[LAB(f, 4)].mean((0, 1)) for f in FAM if LAB(f, 4) in E and LAB(f, 256) in E}
agree = pd.DataFrame([dict(a=a, b=b, spearman=sst.spearmanr(g[a], g[b]).correlation) for a in g for b in g if a < b])
agree.to_csv(os.path.join(OUT, 'per_neuron_context_gain_agreement.csv'), index=False, float_format='%.8f')
print(pd.DataFrame(an).round(3).to_string(index=False)); print(agree.round(3).to_string(index=False))

# %% figure 11
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6)); fig.subplots_adjust(hspace=0.5, wspace=0.35)
ax = axs[0, 0]
for f in FAM:
    d = CG[(CG.family == f) & CG.scope.str.startswith('stim-locking decile')]
    if len(d): ax.errorbar(range(1, 11), d['pct_change'], yerr=d.sd_over_seeds.fillna(0), color=FCOL[f], marker='o', ms=3, lw=1, capsize=1.5, label=f)
ax.axhline(0, color='grey', lw=0.5); ax.set_xticks(range(1, 11)); ax.set_xlabel('stimulus-locking decile of neurons (1 = lowest)'); ax.set_ylabel('change in MAE, C=256 vs C=4 (%)')
ax.set_title('a  Context gain by stimulus locking'); ax.legend(frameon=False)
ax = axs[0, 1]
for i, f in enumerate(FAM):
    d = CG[(CG.family == f) & CG.scope.str.startswith('condition')]
    if len(d): ax.scatter(d['pct_change'], np.arange(len(d)) + (i - 1) * 0.2, color=FCOL[f], s=14, label=f)
ax.set_yticks(range(9)); ax.set_yticklabels([n + ('*' if i in HO else '') for i, n in enumerate(NAMES)]); ax.invert_yaxis(); ax.axvline(0, color='grey', lw=0.5)
ax.set_xlabel('change in MAE, C=256 vs C=4 (%)'); ax.set_title('b  Context gain by condition (* held out)')
ax = axs[1, 0]; A = pd.DataFrame(an).set_index('model')
for i, f in enumerate(FAM):
    xs = [A.loc[LAB(f, c), 'stim_locking_ratio_worst_over_rest'] if LAB(f, c) in A.index else np.nan for c in CTX]
    ax.plot([0 + (i - 1) * 0.08, 1 + (i - 1) * 0.08], xs, color=FCOL[f], marker='o', ms=4, lw=1, label=f)
ax.axhline(1, color='k', lw=0.5, ls=':'); ax.set_xticks([0, 1]); ax.set_xticklabels(['C=4', 'C=256']); ax.set_xlim(-0.4, 1.4)
ax.set_ylabel('stimulus locking, worst 5% / rest (median ratio)'); ax.set_title('c  Anatomy of the worst 5% by context')
ax = axs[1, 1]; im = ax.imshow(J.values, vmin=0, vmax=1, cmap='Blues'); ax.set_xticks(range(len(labs))); ax.set_yticks(range(len(labs)))
ax.set_xticklabels(labs, rotation=60, ha='right', fontsize=6); ax.set_yticklabels(labs, fontsize=6)
for i in range(len(labs)):
    for j in range(len(labs)): ax.text(j, i, f'{J.values[i, j]:.2f}'[1:] if J.values[i, j] < 1 else '1', ha='center', va='center', fontsize=5.5, color='white' if J.values[i, j] > 0.6 else 'black')
ax.set_title('d  Overlap of worst-5% sets (Jaccard)'); fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(os.path.join(FIG, 'fig11_model_families.png')); plt.close(fig)
print('fig11 done')
