# %% [markdown]
# Phase 2 - error anatomy of the reproduced ZAPBench trace baselines.
# Inputs : results/runs/*.npz (per-neuron test MAE[condition, step, neuron], produced by 03/04 scripts)
#          data/raw/derived/*  (train-split-only neuron statistics, parcels, centroids), segmentation dataframe
# Outputs: figures/fig1_*.png ... , results/anatomy/*.csv
# Anatomical region labels are NOT part of the release (verified, see README); spatial parcels (k-means, K=8) are
# used as a labelled proxy. Neuron statistics come from TRAINING-split data only.

# %% imports and style
import glob, json, os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats as sst
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import constants, data, refcompare as rc

ROOT = data.ROOT
RUNS = os.path.join(ROOT, 'results', 'runs')
OUT = os.path.join(ROOT, 'results', 'anatomy'); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(ROOT, 'figures'); os.makedirs(FIG, exist_ok=True)
NAMES = rc.NAMES
TR, HO = rc.TRAIN_IDX, rc.HOLD_IDX
OKABE = dict(black='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73', yellow='#F0E442',
             blue='#0072B2', verm='#D55E00', purple='#CC79A7', grey='#7f7f7f')

def style():
    mpl.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
                         'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans',
                         'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
style()

def letter(ax, s, dx=-0.12, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')

# %% model registry (loaded if present)
REG = {   # label: (glob pattern, colour, linestyle)
    'Mean baseline, C=4':     ('mean_c4.npz', OKABE['grey'], ':'),
    'Mean baseline, C=256':   ('mean_c256.npz', OKABE['grey'], '--'),
    'Stimulus baseline':      ('stimulus_c4.npz', OKABE['green'], ':'),
    'Linear, C=4':            ('linear_c4_base_s*.npz', OKABE['sky'], '-'),
    'Linear, C=256':          ('linear_c256_base_s*.npz', OKABE['blue'], '-'),
    'TSMixer, C=4':           ('tsmixer_c4_base_s*.npz', OKABE['orange'], '-'),
    'TSMixer, C=256':         ('tsmixer_c256_base_s*.npz', OKABE['verm'], '-'),
}
M = {}   # label -> array (n_seeds, 9, 32, F)
for lab, (pat, _, _) in REG.items():
    fs = sorted(glob.glob(os.path.join(RUNS, pat)))
    if fs:
        M[lab] = np.stack([np.load(f)['per_neuron'] for f in fs])
        print(f'{lab}: {len(fs)} run(s)')
F = next(iter(M.values())).shape[-1]
mean_base = M['Mean baseline, C=4'][0]      # (9, 32, F)

# %% neuron metadata (train-split statistics, parcels, centroids, segmentation attributes)
D = os.path.join(data.RAW, 'derived')
stats = pd.read_csv(os.path.join(D, 'stats_raw.csv'))
parcel = np.load(os.path.join(D, 'region_id.npy')).astype(int)
cen = np.load(os.path.join(D, 'centroids.npy'))
seg = pd.DataFrame(json.load(open(os.path.join(data.REF, 'volumes', '20240930', 'segmentation', 'dataframe.json'))))
seg = seg.drop(columns=['image_gz']).sort_values('label').reset_index(drop=True)
meta = stats.copy()
meta['variance'] = meta['std'] ** 2
meta['area_vox'] = seg['area'].to_numpy()
meta['parcel'] = parcel
meta[['cx', 'cy', 'cz']] = cen

# %% Fig 1: error versus horizon, per condition
def fig1():
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.0), sharex=True)
    steps = np.arange(1, 33)
    show = ['Mean baseline, C=4', 'Mean baseline, C=256', 'Stimulus baseline', 'Linear, C=4', 'Linear, C=256',
            'TSMixer, C=4', 'TSMixer, C=256']
    rows = []
    for c, ax in enumerate(axes.ravel()):
        for lab in show:
            if lab not in M: continue
            col, ls = REG[lab][1], REG[lab][2]
            curves = M[lab][:, c].mean(axis=-1)           # (seeds, 32): mean over neurons = official per-condition MAE
            mu, sd = curves.mean(0), curves.std(0, ddof=1) if len(curves) > 1 else np.zeros(32)
            ax.plot(steps, mu, color=col, ls=ls, lw=1.3 if 'baseline' not in lab else 1.0, label=lab)
            if len(curves) > 1: ax.fill_between(steps, mu - sd, mu + sd, color=col, alpha=0.25, lw=0)
            for h in (1, 4, 8, 16, 32):
                rows.append(dict(model=lab, condition=NAMES[c], step=h, mae_mean=mu[h - 1], mae_sd_seeds=sd[h - 1], n_seeds=len(curves)))
        ax.set_title(NAMES[c] + (' (held out)' if c in HO else ''), fontsize=8)
        ax.margins(x=0.02)
        if c % 3 == 0: ax.set_ylabel('MAE')
        if c >= 6: ax.set_xlabel('steps ahead')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, 'fig1_error_vs_horizon_by_condition.png')); plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'error_by_condition_horizon.csv'), index=False, float_format='%.6f')
fig1()
print('fig1 done')

# %% per-neuron error summaries
PRIMARY = next(l for l in ['TSMixer, C=256', 'Linear, C=256', 'TSMixer, C=4', 'Linear, C=4'] if l in M)
print('primary model for neuron-level analysis:', PRIMARY)
def neuron_err(lab, conds=TR, steps=slice(None)):
    """(seeds, F) per-neuron MAE averaged over test windows, the given conditions (equal weight) and steps."""
    return M[lab][:, conds][:, :, steps].mean(axis=(1, 2))
e_seeds = neuron_err(PRIMARY)                  # (seeds, F)
e = e_seeds.mean(0)
e_base = mean_base[TR].mean(axis=(0, 1))       # mean-baseline (C=4) per-neuron error
skill = 1 - e / e_base                         # >0: model beats the mean baseline for that neuron
worst = e >= np.quantile(e, 0.95)
n_worst = int(worst.sum())
print(f'worst 5% = {n_worst} neurons; share of total absolute error {e[worst].sum()/e.sum():.3f}')

# %% Fig 2: error maps over neuron positions (a: absolute MAE, b: relative to mean baseline)
PROJ = [('cx', 'cy'), ('cx', 'cz'), ('cy', 'cz')]
def binned(xv, yv, w_num, w_den, bins=46, min_count=8):
    xb = np.linspace(xv.min(), xv.max(), bins + 1); yb = np.linspace(yv.min(), yv.max(), bins + 1)
    n, _, _ = np.histogram2d(xv, yv, bins=[xb, yb])
    a, _, _ = np.histogram2d(xv, yv, bins=[xb, yb], weights=w_num)
    b, _, _ = np.histogram2d(xv, yv, bins=[xb, yb], weights=w_den)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = a / b
    r[n < min_count] = np.nan
    return xb, yb, r.T

def parcel_labels(ax, a, b):
    for k in range(8):
        m = parcel == k
        ax.text(meta[a][m].mean(), meta[b][m].mean(), str(k), fontsize=6, ha='center', va='center', color='white', fontweight='bold',
                bbox=dict(boxstyle='circle,pad=0.1', fc='#000000AA', ec='none'))

def map_rows(fig, rows, fname):
    ext = {a: np.ptp(meta[a]) for a in ('cx', 'cy', 'cz')}
    wr = [ext['cx'], ext['cx'], ext['cy']]
    gs = fig.add_gridspec(len(rows), 4, width_ratios=wr + [60], wspace=0.65, hspace=0.3)
    for r, (title, num, den, cmap, center) in enumerate(rows):
        vals = [binned(meta[a].to_numpy(), meta[b].to_numpy(), num, den) for a, b in PROJ]
        allv = np.concatenate([v[2][np.isfinite(v[2])] for v in vals])
        if center is None:
            norm = mpl.colors.Normalize(np.quantile(allv, 0.02), np.quantile(allv, 0.98))
        else:
            half = max(abs(np.quantile(allv, 0.02) - center), abs(np.quantile(allv, 0.98) - center))
            norm = mpl.colors.TwoSlopeNorm(center, center - half, center + half)
        for c, (a, b) in enumerate(PROJ):
            ax = fig.add_subplot(gs[r, c]); xb, yb, R = vals[c]
            im = ax.pcolormesh(xb, yb, R, cmap=cmap, norm=norm, shading='flat', rasterized=True)
            ax.set_aspect('equal', adjustable='box', anchor='N')
            ax.set_xlabel(a.replace('c', 'centroid ')); ax.set_ylabel(b.replace('c', 'centroid '))
            parcel_labels(ax, a, b)
            if c == 0: letter(ax, 'abcdef'[r], dx=-0.38)
        cax = fig.add_subplot(gs[r, 3]); cb = fig.colorbar(im, cax=cax); cb.set_label(title, fontsize=7)
        cax.set_position(cax.get_position())
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)

def fig2():
    fig = plt.figure(figsize=(7.2, 6.9))
    map_rows(fig, [('Mean MAE per neuron\n(' + PRIMARY + ')', e, np.ones(F), 'viridis', None),
                   ('MAE / MAE of mean baseline\n(>1: worse than baseline)', e, e_base, 'RdBu_r', 1.0)],
             'fig2_error_maps_over_neuron_positions.png')
fig2(); print('fig2 done')

# %% worst-5% characterization table
STATCOLS = ['std', 'tau', 'roughness', 'stim_locking', 'cond_var_frac', 'mean', 'area_vox']
LABELS = {'std': 'activity SD (amplitude)', 'tau': 'autocorrelation time', 'roughness': 'roughness (noise proxy)',
          'stim_locking': 'stimulus locking', 'cond_var_frac': 'condition-mean variance share',
          'mean': 'mean activity', 'area_vox': 'segment size'}
rng = np.random.default_rng(0)
rows = []
for c in STATCOLS:
    v = meta[c].to_numpy(); a, b = v[worst], v[~worst]
    bs = [np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(400)]
    u = sst.mannwhitneyu(a, b, alternative='two-sided')
    rows.append(dict(stat=c, median_worst5=np.median(a), median_rest=np.median(b), ratio=np.median(a) / np.median(b),
                     ratio_ci_lo=np.quantile(bs, 0.025), ratio_ci_hi=np.quantile(bs, 0.975),
                     auc_worst_gt_rest=u.statistic / (len(a) * len(b)), spearman_with_mae=sst.spearmanr(v, e).correlation))
wt = pd.DataFrame(rows); wt.to_csv(os.path.join(OUT, 'worst5_vs_rest_stats.csv'), index=False, float_format='%.5f')
pe = pd.DataFrame({'parcel': range(8), 'n_neurons': np.bincount(parcel, minlength=8), 'n_worst': np.bincount(parcel[worst], minlength=8)})
pe['share_all'] = pe.n_neurons / F; pe['share_worst'] = pe.n_worst / n_worst; pe['enrichment'] = pe.share_worst / pe.share_all
pe['mean_mae'] = [e[parcel == k].mean() for k in range(8)]
pe['mean_mae_over_baseline'] = [e[parcel == k].mean() / e_base[parcel == k].mean() for k in range(8)]
pe.to_csv(os.path.join(OUT, 'worst5_parcel_enrichment.csv'), index=False, float_format='%.5f')

# stability of the worst-5% set: across seeds, across models, and across conditions
def worst_set(v): return v >= np.quantile(v, 0.95)
def jacc(a, b): return (a & b).sum() / (a | b).sum()
stab = []
if len(e_seeds) > 1:
    for i in range(len(e_seeds)):
        for j in range(i + 1, len(e_seeds)):
            stab.append(dict(kind='seed vs seed', a=f'{PRIMARY} s{i}', b=f's{j}', jaccard=jacc(worst_set(e_seeds[i]), worst_set(e_seeds[j]))))
for lab in M:
    if lab == PRIMARY or 'baseline' in lab: continue
    stab.append(dict(kind='model vs model', a=PRIMARY, b=lab, jaccard=jacc(worst, worst_set(neuron_err(lab).mean(0)))))
cond_sets = {NAMES[c]: worst_set(M[PRIMARY][:, c].mean(axis=(0, 1))) for c in range(9)}
for k, s in cond_sets.items():
    stab.append(dict(kind='overall vs single condition', a=PRIMARY, b=k, jaccard=jacc(worst, s)))
stab.append(dict(kind='absolute vs relative error', a='worst 5% by MAE', b='worst 5% by MAE / baseline MAE', jaccard=jacc(worst, worst_set(e / e_base))))
stab = pd.DataFrame(stab); stab.to_csv(os.path.join(OUT, 'worst5_stability.csv'), index=False, float_format='%.4f')
print(stab.round(3).to_string())

# %% Fig 3: characterization of the worst 5% of neurons
def fig3():
    fig = plt.figure(figsize=(7.2, 6.6))
    gs_top = fig.add_gridspec(1, 2, width_ratios=[1, 1.45], left=0.08, right=0.98, top=0.97, bottom=0.60, wspace=0.85)
    gs_bot = fig.add_gridspec(1, 3, left=0.08, right=0.98, top=0.46, bottom=0.08, wspace=0.65)
    # a: cumulative share of total error
    ax = fig.add_subplot(gs_top[0, 0]); letter(ax, 'a', dx=-0.2)
    for lab, v, col in [(PRIMARY, e, OKABE['blue']), ('Mean baseline, C=4', e_base, OKABE['grey'])]:
        s = np.sort(v)[::-1]; cs = np.cumsum(s) / s.sum()
        ax.plot(np.arange(1, F + 1) / F * 100, cs * 100, color=col, lw=1.3, label=lab)
    ax.axvline(5, color='k', lw=0.6, ls=':'); ax.plot([0, 100], [0, 100], color='#bbbbbb', lw=0.6)
    sh = e[worst].sum() / e.sum() * 100
    ax.annotate(f'worst 5% of\nneurons: {sh:.0f}%\nof all error', xy=(5, sh), xytext=(52, 20), fontsize=6.5, va='bottom', arrowprops=dict(arrowstyle='-', lw=0.5))
    ax.set_xlabel('neurons ranked by error (%)'); ax.set_ylabel('share of total error (%)'); ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1.02, 0.0), handlelength=1.2, fontsize=6.5)
    # b: statistics, worst vs rest
    ax = fig.add_subplot(gs_top[0, 1]); letter(ax, 'b', dx=-0.5)
    order = list(wt.sort_values('ratio').stat)
    y = np.arange(len(order))
    for i, s in enumerate(order):
        r = wt[wt.stat == s].iloc[0]
        ax.plot([np.log2(r.ratio_ci_lo), np.log2(r.ratio_ci_hi)], [i, i], color=OKABE['verm'], lw=1.2)
        ax.plot(np.log2(r.ratio), i, 'o', color=OKABE['verm'], ms=4)
        ax.text(np.log2(r.ratio_ci_hi) + 0.08, i, f'{r.ratio:.2f}x', va='center', fontsize=7)
    ax.axvline(0, color='k', lw=0.6); ax.set_yticks(y); ax.set_yticklabels([LABELS[s] for s in order])
    ax.set_xlabel('median in worst 5% / median in remaining 95%')
    ax.set_xticks([-1, 0, 1, 2, 3]); ax.set_xticklabels(['0.5x', '1x', '2x', '4x', '8x']); ax.set_xlim(-1.3, 3.6)
    # c: parcel enrichment
    ax = fig.add_subplot(gs_bot[0, 0]); letter(ax, 'c', dx=-0.2)
    ax.bar(pe.parcel, pe.enrichment, color=OKABE['sky'], width=0.7); ax.axhline(1, color='k', lw=0.6)
    ax.set_xlabel('spatial parcel'); ax.set_ylabel('worst-5% share / parcel size share'); ax.set_xticks(range(8))
    # d: horizon profile, worst vs rest (relative to own step-1 error)
    ax = fig.add_subplot(gs_bot[0, 1]); letter(ax, 'd', dx=-0.2)
    prof = M[PRIMARY][:, TR].mean(axis=1)            # (seeds, 32, F)
    steps = np.arange(1, 33)
    for name, mask, col in [('worst 5%', worst, OKABE['verm']), ('other 95%', ~worst, OKABE['blue'])]:
        c = prof[:, :, mask].mean(-1); c = c / c[:, :1]
        ax.plot(steps, c.mean(0), color=col, label=name)
        if len(c) > 1: ax.fill_between(steps, c.mean(0) - c.std(0, ddof=1), c.mean(0) + c.std(0, ddof=1), color=col, alpha=0.25, lw=0)
    ax.set_xlabel('steps ahead'); ax.set_ylabel('MAE / MAE at step 1'); ax.legend(frameon=False)
    # e: stability matrix
    ax = fig.add_subplot(gs_bot[0, 2]); letter(ax, 'e', dx=-0.45)
    items = [(k, s) for k, s in cond_sets.items()]
    jm = np.array([[jacc(a, b) for _, b in items] for _, a in items])
    im = ax.imshow(jm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(9)); ax.set_xticklabels([k for k, _ in items], rotation=90, fontsize=6); ax.set_yticks(range(9)); ax.set_yticklabels([k for k, _ in items], fontsize=6)
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f'{jm[i, j]:.1f}'.lstrip('0') if jm[i, j] < 1 else '1', ha='center', va='center', fontsize=5, color='white' if jm[i, j] > 0.55 else 'k')
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label('Jaccard overlap of worst-5% sets', fontsize=6)
    fig.savefig(os.path.join(FIG, 'fig3_worst5pct_neurons_characterization.png')); plt.close(fig)
fig3(); print('fig3 done')

# %% Fig 4: error versus neuron statistics (deciles)
def decile_curve(v, y, n=10):
    q = np.quantile(v, np.linspace(0, 1, n + 1)); idx = np.clip(np.searchsorted(q, v, side='right') - 1, 0, n - 1)
    med = np.array([np.median(y[idx == k]) for k in range(n)])
    lo = np.array([np.quantile(y[idx == k], 0.25) for k in range(n)]); hi = np.array([np.quantile(y[idx == k], 0.75) for k in range(n)])
    return med, lo, hi, np.array([np.median(v[idx == k]) for k in range(n)])

def fig4():
    cols = [('std', 'activity SD', True), ('tau', 'autocorrelation time (steps)', True),
            ('stim_locking', 'stimulus locking (R$^2$)', True), ('roughness', 'roughness (noise proxy)', False)]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), sharex='col')
    tab = []
    for j, (c, lab, logx) in enumerate(cols):
        v = meta[c].to_numpy()
        for i, (y, ylab) in enumerate([(e, 'per-neuron MAE'), (e / e_base, 'MAE / MAE of mean baseline')]):
            med, lo, hi, xm = decile_curve(v, y)
            ax = axes[i, j]
            ax.fill_between(range(10), lo, hi, color=OKABE['sky'], alpha=0.4, lw=0); ax.plot(range(10), med, 'o-', color=OKABE['blue'], ms=3, lw=1.2)
            if i == 1: ax.axhline(1, color='k', lw=0.6, ls=':')
            ax.set_xticks([0, 9]); ax.set_xticklabels([f'{xm[0]:.2g}', f'{xm[-1]:.2g}'])
            if i == 1: ax.set_xlabel(lab + '\n(decile medians)')
            if j == 0: ax.set_ylabel(ylab)
            for k in range(10): tab.append(dict(stat=c, decile=k + 1, stat_median=xm[k], metric=ylab, median=med[k], q25=lo[k], q75=hi[k]))
        letter(axes[0, j], 'abcd'[j], dx=-0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig4_error_vs_neuron_statistics.png')); plt.close(fig)
    pd.DataFrame(tab).to_csv(os.path.join(OUT, 'error_vs_statistic_deciles.csv'), index=False, float_format='%.5f')
fig4(); print('fig4 done')

# %% Fig 5: parcels x conditions
def fig5():
    ratio = np.zeros((8, 9)); absm = np.zeros((8, 9))
    for k in range(8):
        for c in range(9):
            m = parcel == k
            absm[k, c] = M[PRIMARY][:, c].mean(axis=(0, 1))[m].mean()
            ratio[k, c] = absm[k, c] / mean_base[c].mean(axis=0)[m].mean()
    pd.DataFrame(absm, columns=NAMES).assign(parcel=range(8)).to_csv(os.path.join(OUT, 'mae_by_parcel_condition.csv'), index=False, float_format='%.5f')
    pd.DataFrame(ratio, columns=NAMES).assign(parcel=range(8)).to_csv(os.path.join(OUT, 'mae_over_baseline_by_parcel_condition.csv'), index=False, float_format='%.5f')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, A, title, cmap, norm, fmt in [(axes[0], absm, 'MAE (' + PRIMARY + ')', 'viridis', None, '{:.3f}'),
                                        (axes[1], ratio, 'MAE / MAE of mean baseline (C=4)', 'RdBu_r', mpl.colors.TwoSlopeNorm(1.0, 0.7, 1.3), '{:.2f}')]:
        im = ax.imshow(A, cmap=cmap, norm=norm, aspect='auto')
        ax.set_xticks(range(9)); ax.set_xticklabels([n + ('*' if i in HO else '') for i, n in enumerate(NAMES)], rotation=60, ha='right', fontsize=6)
        ax.set_yticks(range(8)); ax.set_ylabel('spatial parcel')
        for i in range(8):
            for j in range(9):
                ax.text(j, i, fmt.format(A[i, j]).lstrip('0') if fmt.endswith('3f}') else fmt.format(A[i, j]), ha='center', va='center', fontsize=5, color='w' if (norm is None and A[i, j] > np.median(A)) else 'k')
        cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label(title, fontsize=6)
    letter(axes[0], 'a', dx=-0.2); letter(axes[1], 'b', dx=-0.2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig5_error_by_parcel_and_condition.png')); plt.close(fig)
fig5(); print('fig5 done')
