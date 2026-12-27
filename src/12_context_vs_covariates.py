# %% [markdown]
# Phase 3b - what do longer context and cheap covariates each buy, and where?
# Compares TSMixer C=4 (base) with (a) TSMixer C=256 and (b) TSMixer C=4 + all covariates (ALL), seed by seed (same seed index),
# by horizon, stimulus condition and neuron group; also asks whether the same neurons gain from both, and how the anatomy of the
# worst 5% neurons changes between models. Inputs: results/runs/*.npz and data/raw/derived/stats_raw.csv (train-split statistics).
# Outputs: results/context/*.csv and figures/fig8_context_vs_covariates.png

# %% imports and style
import glob, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats as sst
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import data, refcompare as rc

ROOT = data.ROOT
RUNS = os.path.join(ROOT, 'results', 'runs')
OUT = os.path.join(ROOT, 'results', 'context'); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(ROOT, 'figures'); os.makedirs(FIG, exist_ok=True)
NAMES, TR, HO = rc.NAMES, rc.TRAIN_IDX, rc.HOLD_IDX
mpl.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'normal',
                     'axes.titlelocation': 'left', 'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'font.family': 'DejaVu Sans', 'axes.linewidth': 0.6})
BLUE, VERM, GREY, GREEN = '#0072B2', '#D55E00', '#7f7f7f', '#009E73'

# %% load reductions only (keeps memory low): per-neuron error by step (mean over the 8 training conditions) and per-condition curves
PAT = {'Linear C=4': 'linear_c4_base_s*.npz', 'TSMixer C=4': 'tsmixer_c4_base_s*.npz', 'TSMixer C=4 + ALL': 'tsmixer_c4_ALL_s*.npz',
       'Linear C=4 + ALL': 'linear_c4_ALL_s*.npz', 'TSMixer C=256': 'tsmixer_c256_base_s*.npz', 'TSMixer C=256 + ALL': 'tsmixer_c256_ALL_s*.npz', 'Mean C=4': 'mean_c4.npz'}
E = {}   # label -> (seeds, 32, F)   neuron error per step, mean over training conditions (equal weight)
C = {}   # label -> (seeds, 9, 32)   mean over neurons (official per-condition curves)
D = {}   # label -> (seeds, F)      dark-condition per-neuron error (mean over the 32 steps)
for lab, pat in PAT.items():
    fs = sorted(glob.glob(os.path.join(RUNS, pat)))
    if not fs: continue
    es, cs, ds = [], [], []
    for f in fs:
        a = np.load(f)['per_neuron']
        es.append(a[TR].mean(0)); cs.append(a.mean(-1)); ds.append(a[8].mean(0)); del a
    E[lab], C[lab], D[lab] = np.stack(es), np.stack(cs), np.stack(ds)
    print(lab, len(fs), 'runs')
F = E['TSMixer C=4'].shape[-1]

# %% neuron statistics (training split only)
st = pd.read_csv(os.path.join(data.RAW, 'derived', 'stats_raw.csv'))
STATS = ['std', 'tau', 'roughness', 'stim_locking', 'mean']

def ratio_ci(x, w, n_boot=400, seed=0):
    """Ratio of medians (worst 5% / rest) with a bootstrap 95% interval over neurons."""
    rng = np.random.default_rng(seed)
    r = np.median(x[w]) / np.median(x[~w])
    idx_w, idx_r = np.flatnonzero(w), np.flatnonzero(~w)
    b = [np.median(x[rng.choice(idx_w, idx_w.size)]) / np.median(x[rng.choice(idx_r, idx_r.size)]) for _ in range(n_boot)]
    return r, np.percentile(b, 2.5), np.percentile(b, 97.5)

# %% (A) anatomy of the worst 5% neurons, per model (worst = top 5% of that model's own mean error)
rows = []
worst_sets = {}
for lab in ['Linear C=4', 'TSMixer C=4', 'TSMixer C=4 + ALL', 'TSMixer C=256']:
    if lab not in E: continue
    e = E[lab].mean(axis=(0, 1)); w = e >= np.quantile(e, 0.95); worst_sets[lab] = w
    for s in STATS:
        r, lo, hi = ratio_ci(st[s].to_numpy(), w)
        rows.append(dict(model=lab, stat=s, ratio_worst5_over_rest=r, ci_lo=lo, ci_hi=hi, share_of_total_error=e[w].sum() / e.sum()))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'worst5_anatomy_by_model.csv'), index=False, float_format='%.4f')
jac = lambda a, b: (a & b).sum() / (a | b).sum()
pd.DataFrame([dict(a=a, b=b, jaccard=jac(worst_sets[a], worst_sets[b])) for a in worst_sets for b in worst_sets if a < b]).to_csv(
    os.path.join(OUT, 'worst5_overlap_between_models.csv'), index=False, float_format='%.4f')

# %% (B) gains relative to TSMixer C=4, same seed index: by horizon, condition, neuron group
base = E['TSMixer C=4']; nS = base.shape[0]
VAR = {'Longer context (C=256)': 'TSMixer C=256', 'All covariates (C=4)': 'TSMixer C=4 + ALL'}
if 'TSMixer C=256 + ALL' in E: VAR['Context + covariates (C=256 + all)'] = 'TSMixer C=256 + ALL'
def pct(var_arr, base_arr):                  # per-seed percent change of group-mean error; arrays (seeds, ...)
    return 100 * (var_arr / base_arr - 1)

res = []
# horizon (grand mean over neurons of the per-step error)
for name, lab in VAR.items():
    d = pct(E[lab].mean(-1), base.mean(-1))   # (seeds, 32)
    for h in range(32):
        res.append(dict(variant=name, axis='horizon', level=h + 1, pct_mean=d[:, h].mean(), pct_sd=d[:, h].std(ddof=1), n_seeds=nS))
# condition (official per-condition MAE, mean over 32 steps)
for name, lab in VAR.items():
    d = pct(C[lab].mean(-1), C['TSMixer C=4'].mean(-1))   # (seeds, 9)
    for c in range(9):
        res.append(dict(variant=name, axis='condition', level=NAMES[c] + (' (held out)' if c in HO else ''), pct_mean=d[:, c].mean(), pct_sd=d[:, c].std(ddof=1), n_seeds=nS))
# neuron groups (mean over the 32 steps)
e_b = base.mean(1)                            # (seeds, F)
groups = {}
q = lambda x, k: np.digitize(x, np.quantile(x, np.linspace(0, 1, 11)[1:-1]))   # decile index 0..9
for s in ['std', 'stim_locking', 'tau']:
    dec = q(st[s].to_numpy(), 10)
    for k in range(10): groups[(f'decile of {s}', k + 1)] = dec == k
wb = base.mean(axis=(0, 1)); groups[('baseline error', 'worst 5%')] = wb >= np.quantile(wb, 0.95); groups[('baseline error', 'rest')] = ~groups[('baseline error', 'worst 5%')]
for name, lab in VAR.items():
    ev = E[lab].mean(1)
    for (ax_, lv), m in groups.items():
        d = pct(ev[:, m].sum(1), e_b[:, m].sum(1))
        res.append(dict(variant=name, axis=ax_, level=lv, pct_mean=d.mean(), pct_sd=d.std(ddof=1), n_seeds=nS, n_neurons=int(m.sum())))
R = pd.DataFrame(res); R.to_csv(os.path.join(OUT, 'context_vs_covariate_gain.csv'), index=False, float_format='%.4f')
R['level'] = R['level'].astype(str)   # mixed numeric / text levels; numeric axes are converted back when plotting

# %% (C) do the same neurons gain from both? (relative gain per neuron, seed-averaged)
g_ctx = 1 - E['TSMixer C=256'].mean(axis=(0, 1)) / base.mean(axis=(0, 1))
g_all = 1 - E['TSMixer C=4 + ALL'].mean(axis=(0, 1)) / base.mean(axis=(0, 1))
rho = sst.spearmanr(g_ctx, g_all)
lowamp = st['std'].to_numpy() <= np.quantile(st['std'], 0.1)
hi_lock = st['stim_locking'].to_numpy() >= np.quantile(st['stim_locking'], 0.9)
summary = dict(spearman_gain_context_vs_gain_all=rho.statistic, median_gain_context_pct=100 * np.median(g_ctx), median_gain_all_pct=100 * np.median(g_all),
               frac_neurons_improved_context=(g_ctx > 0).mean(), frac_neurons_improved_all=(g_all > 0).mean(),
               median_gain_context_lowest_std_decile_pct=100 * np.median(g_ctx[lowamp]), median_gain_all_lowest_std_decile_pct=100 * np.median(g_all[lowamp]),
               median_gain_context_top_lock_decile_pct=100 * np.median(g_ctx[hi_lock]), median_gain_all_top_lock_decile_pct=100 * np.median(g_all[hi_lock]))
pd.Series(summary).to_csv(os.path.join(OUT, 'neuron_level_gain_summary.csv'), header=['value'], float_format='%.4f')
print(pd.Series(summary).round(4).to_string())

# %% (D) skill versus the mean baseline: lowest-amplitude neurons and the dark condition, per model
parcel = np.load(os.path.join(data.RAW, 'derived', 'region_id.npy')).astype(int)
MODELS = ['Linear C=4', 'TSMixer C=4', 'TSMixer C=4 + ALL', 'TSMixer C=256']
e_mb = E['Mean C=4'].mean(axis=(0, 1)); d_mb = D['Mean C=4'].mean(0)
low = st['std'].to_numpy() <= np.quantile(st['std'], 0.1)
def boot_median(x, n_boot=400, seed=1):
    rng = np.random.default_rng(seed); b = [np.median(x[rng.integers(0, x.size, x.size)]) for _ in range(n_boot)]
    return np.median(x), np.percentile(b, 2.5), np.percentile(b, 97.5)
srows, dark_ratio = [], {}
for lab in MODELS:
    e_m = E[lab].mean(axis=(0, 1)); d_m = D[lab].mean(0)
    med, lo, hi = boot_median((e_m / e_mb)[low])
    dr = np.array([d_m[parcel == k].mean() / d_mb[parcel == k].mean() for k in range(8)]); dark_ratio[lab] = dr
    srows.append(dict(model=lab, beat_mean_baseline_pct=100 * (1 - e_m.mean() / e_mb.mean()), lowest_std_decile_median_ratio=med, ratio_ci_lo=lo, ratio_ci_hi=hi,
                      dark_ratio_min_parcel=dr.min(), dark_ratio_max_parcel=dr.max(), dark_parcels_above_1=int((dr > 1).sum()),
                      dark_mean_ratio_all_neurons=d_m.mean() / d_mb.mean()))
pd.DataFrame(srows).to_csv(os.path.join(OUT, 'skill_vs_mean_baseline_by_model.csv'), index=False, float_format='%.4f')
pd.DataFrame(dark_ratio, index=[f'parcel {k}' for k in range(8)]).to_csv(os.path.join(OUT, 'dark_ratio_by_parcel_and_model.csv'), float_format='%.4f')
print(pd.DataFrame(srows).round(3).to_string(index=False))

# %% Fig 9: how the anatomy of failure changes with model
MCOL = {'Linear C=4': '#56B4E9', 'TSMixer C=4': '#E69F00', 'TSMixer C=4 + ALL': '#009E73', 'TSMixer C=256': VERM}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 0.9, 1.1], wspace=0.85))
ax = axs[0]
sts = [('std', 'activity SD'), ('tau', 'autocorrelation time'), ('stim_locking', 'stimulus locking'), ('roughness', 'roughness')]
A9 = pd.read_csv(os.path.join(OUT, 'worst5_anatomy_by_model.csv'))
for j, lab in enumerate(MODELS):
    for i, (sk, _) in enumerate(sts):
        r = A9[(A9.model == lab) & (A9.stat == sk)].iloc[0]; y = i + (j - 1.5) * 0.17
        ax.plot([np.log2(r.ci_lo), np.log2(r.ci_hi)], [y, y], color=MCOL[lab], lw=1.0); ax.plot(np.log2(r.ratio_worst5_over_rest), y, 'o', color=MCOL[lab], ms=3.5, label=lab if i == 0 else None)
ax.axvline(0, color='k', lw=0.6); ax.set_yticks(range(len(sts))); ax.set_yticklabels([t for _, t in sts]); ax.invert_yaxis()
ax.set_xticks([-1, 0, 1, 2, 3]); ax.set_xticklabels(['0.5x', '1x', '2x', '4x', '8x']); ax.set_xlabel('median in worst 5% / median in rest')
ax.legend(frameon=False, loc='lower right', fontsize=6, handletextpad=0.2); ax.set_title('Worst-5% neurons'); ax.text(-0.5, 1.08, 'a', transform=ax.transAxes, fontsize=10, fontweight='bold')
ax = axs[1]; SK = pd.DataFrame(srows)
for j, r in SK.iterrows():
    ax.plot([r.ratio_ci_lo, r.ratio_ci_hi], [j, j], color=MCOL[r.model], lw=1.0); ax.plot(r.lowest_std_decile_median_ratio, j, 'o', color=MCOL[r.model], ms=4)
ax.axvline(1, color='k', lw=0.6, ls=':'); ax.set_yticks(range(4)); ax.set_yticklabels([m.replace(' + ', '\n+ ') for m in SK.model], fontsize=6.5); ax.invert_yaxis()
ax.set_xlabel('MAE / mean-baseline MAE'); ax.set_title('Lowest-amplitude decile'); ax.text(-0.75, 1.08, 'b', transform=ax.transAxes, fontsize=10, fontweight='bold')
ax = axs[2]
for j, lab in enumerate(MODELS):
    ax.plot(range(8), dark_ratio[lab], 'o-', color=MCOL[lab], ms=3, lw=0.9, label=lab)
ax.axhline(1, color='k', lw=0.6, ls=':'); ax.set_xticks(range(8)); ax.set_xlabel('spatial parcel'); ax.set_ylabel('MAE / mean-baseline MAE'); ax.set_title('Dark condition')
ax.text(-0.3, 1.08, 'c', transform=ax.transAxes, fontsize=10, fontweight='bold')
fig.savefig(os.path.join(FIG, 'fig9_failure_anatomy_by_model.png')); plt.close(fig)
print('fig9 done')

# %% (E) what do covariates add on top of long context? (same seed index, versus TSMixer C=256 base) and is the combination additive?
if 'TSMixer C=256 + ALL' in E:
    b256 = E['TSMixer C=256']; v256 = E['TSMixer C=256 + ALL']; rows2 = []
    for h in range(32):
        d = pct(v256.mean(-1)[:, h], b256.mean(-1)[:, h])
        rows2.append(dict(axis='horizon', level=str(h + 1), pct_mean=d.mean(), pct_sd=d.std(ddof=1), n_seeds=len(d)))
    dc = pct(C['TSMixer C=256 + ALL'].mean(-1), C['TSMixer C=256'].mean(-1))
    for c in range(9):
        rows2.append(dict(axis='condition', level=NAMES[c] + (' (held out)' if c in HO else ''), pct_mean=dc[:, c].mean(), pct_sd=dc[:, c].std(ddof=1), n_seeds=dc.shape[0]))
    e_b256, e_v256 = b256.mean(1), v256.mean(1)
    g256 = dict(groups); wb256 = b256.mean(axis=(0, 1)); g256[('baseline error (C=256)', 'worst 5%')] = wb256 >= np.quantile(wb256, 0.95); g256[('baseline error (C=256)', 'rest')] = ~g256[('baseline error (C=256)', 'worst 5%')]
    for (ax_, lv), m in g256.items():
        d = pct(e_v256[:, m].sum(1), e_b256[:, m].sum(1))
        rows2.append(dict(axis=ax_, level=str(lv), pct_mean=d.mean(), pct_sd=d.std(ddof=1), n_seeds=len(d), n_neurons=int(m.sum())))
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, 'covariates_on_top_of_context.csv'), index=False, float_format='%.4f')
    # additivity on the grand average and on stimulus-locking deciles (seed-paired, relative to TSMixer C=4)
    arows = []
    def add_row(name, ctx_, cov_, comb_):
        exp_mult = (1 + ctx_ / 100) * (1 + cov_ / 100) - 1
        arows.append(dict(scope=name, context_pct=ctx_.mean(), covariates_pct=cov_.mean(), observed_combined_pct=comb_.mean(), combined_sd_pp=comb_.std(ddof=1),
                          expected_if_multiplicative_pct=100 * exp_mult.mean(), shortfall_pp=comb_.mean() - 100 * exp_mult.mean()))
    gm_ = lambda lab: E[lab].mean(axis=(1, 2))              # grand average over steps and neurons (training conditions)
    add_row('grand average', pct(gm_('TSMixer C=256'), gm_('TSMixer C=4')), pct(gm_('TSMixer C=4 + ALL'), gm_('TSMixer C=4')), pct(gm_('TSMixer C=256 + ALL'), gm_('TSMixer C=4')))
    for k in (1, 5, 10):
        m = groups[('decile of stim_locking', k)]
        f = lambda lab: E[lab].mean(1)[:, m].sum(1)
        add_row(f'stimulus-locking decile {k}', pct(f('TSMixer C=256'), f('TSMixer C=4')), pct(f('TSMixer C=4 + ALL'), f('TSMixer C=4')), pct(f('TSMixer C=256 + ALL'), f('TSMixer C=4')))
    pd.DataFrame(arows).to_csv(os.path.join(OUT, 'additivity_context_and_covariates.csv'), index=False, float_format='%.4f')
    print(pd.DataFrame(arows).round(2).to_string(index=False))

# %% Fig 8
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
cols = {'Longer context (C=256)': VERM, 'All covariates (C=4)': BLUE, 'Context + covariates (C=256 + all)': GREEN}
ax = axs[0, 0]
for name in VAR:
    s_ = R[(R.variant == name) & (R.axis == 'horizon')]
    xs = s_.level.astype(float).to_numpy()
    ax.plot(xs, s_.pct_mean, color=cols[name], lw=1.4, label=name)
    ax.fill_between(xs, (s_.pct_mean - s_.pct_sd).to_numpy(), (s_.pct_mean + s_.pct_sd).to_numpy(), color=cols[name], alpha=0.25, lw=0)
ax.axhline(0, color=GREY, lw=0.6); ax.set_xlabel('steps ahead'); ax.set_ylabel('change in MAE vs TSMixer C=4 (%)'); ax.legend(frameon=False)
ax.set_title('By horizon'); ax.text(-0.14, 1.06, 'a', transform=ax.transAxes, fontsize=10, fontweight='bold')
for ax, (axname, ttl, lt) in zip([axs[0, 1], axs[1, 0]], [('decile of stim_locking', 'By stimulus locking (decile of neurons)', 'b'), ('decile of std', 'By activity SD (decile of neurons)', 'c')]):
    for name in VAR:
        s_ = R[(R.variant == name) & (R.axis == axname)]
        ax.errorbar(s_.level.astype(float), s_.pct_mean, yerr=s_.pct_sd, color=cols[name], lw=1.2, marker='o', ms=3, capsize=1.5, label=name)
    ax.axhline(0, color=GREY, lw=0.6); ax.set_xlabel('decile (1 = lowest)'); ax.set_ylabel('change in MAE vs TSMixer C=4 (%)'); ax.set_xticks(range(1, 11))
    ax.set_title(ttl); ax.text(-0.14, 1.06, lt, transform=ax.transAxes, fontsize=10, fontweight='bold')
ax = axs[1, 1]; w = 0.8 / len(VAR)
for i, name in enumerate(VAR):
    s_ = R[(R.variant == name) & (R.axis == 'condition')].reset_index(drop=True)
    ax.bar(np.arange(9) + (i - (len(VAR) - 1) / 2) * w, s_.pct_mean, w, yerr=s_.pct_sd, color=cols[name], capsize=1.5, label=name,
           hatch=None, error_kw=dict(lw=0.7))
ax.set_xticks(range(9)); ax.set_xticklabels([n + ('*' if i in HO else '') for i, n in enumerate(NAMES)], rotation=45, ha='right')
ax.axhline(0, color=GREY, lw=0.6); ax.set_ylabel('change in MAE vs TSMixer C=4 (%)'); ax.set_title('By condition (* = held out)')
ax.text(-0.14, 1.06, 'd', transform=ax.transAxes, fontsize=10, fontweight='bold')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig8_context_vs_covariates.png')); plt.close(fig)
print('fig8 done')
