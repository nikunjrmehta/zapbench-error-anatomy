# %% [markdown]
# Phase 3 - cheap interventions: stimulus covariates, neuron position, activity statistics, per-region models.
# Reads results/runs/<kind>_c<ctx>_<variant>[_regions]_s<seed>.npz, compares each variant with the base model
# (same kind and context, same seed index) and writes results/interventions/*.csv and figures/fig6_*, fig7_*.
# Seed variability: mean and SD across the 3 seeds; paired differences use matching seed indices.

# %% imports
import glob, json, os, sys, re
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import constants, data, refcompare as rc

ROOT = data.ROOT
RUNS = os.path.join(ROOT, 'results', 'runs')
OUT = os.path.join(ROOT, 'results', 'interventions'); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(ROOT, 'figures')
NAMES, TR, HO = rc.NAMES, rc.TRAIN_IDX, rc.HOLD_IDX
OKABE = dict(black='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73', yellow='#F0E442',
             blue='#0072B2', verm='#D55E00', purple='#CC79A7', grey='#7f7f7f')
mpl.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.linewidth': 0.6})
def letter(ax, s, dx=-0.12, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')

VARIANT_LABEL = {'base': 'base model', 'S': '+ stimulus (shared)', 'P': '+ position', 'A': '+ activity statistics',
                 'SxA': '+ stimulus x activity stats', 'SxP': '+ stimulus x position', 'ALL': '+ all covariates',
                 'base_regions': 'per-parcel models (8)'}

# %% load every run
runs = {}   # (kind, ctx, variant) -> {seed: dict(per_neuron, mae)}
for f in glob.glob(os.path.join(RUNS, '*_c*_s*.npz')):
    m = re.match(r'(linear|tsmixer)_c(\d+)_(\w+?)_s(\d+)\.npz', os.path.basename(f))
    if not m: continue
    kind, ctx, var, seed = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    z = np.load(f)
    runs.setdefault((kind, ctx, var), {})[seed] = dict(mae=z['mae'], per_neuron=z['per_neuron'], steps=int(z['steps']))
print({k: sorted(v) for k, v in runs.items()})

# %% summary of grand-average MAE per variant, with paired differences to the base model
def grand(a): return a[TR].mean(axis=0)          # (32,) per-step grand average over the 8 training conditions
rows = []
for (kind, ctx, var), d in sorted(runs.items()):
    if var == 'base' or (kind, ctx, 'base') not in runs: continue
    b = runs[(kind, ctx, 'base')]
    seeds = sorted(set(d) & set(b))
    if not seeds: continue
    for scope, fn in [('grand_mean32', lambda a: grand(a).mean()), ('grand_step1', lambda a: grand(a)[0]),
                      ('grand_step8', lambda a: grand(a)[7]), ('grand_step32', lambda a: grand(a)[-1]),
                      ('taxis_holdout_mean32', lambda a: a[HO].mean(axis=0).mean())] + \
                     [(f'{n}_mean32', (lambda a, c=c: a[c].mean())) for c, n in enumerate(NAMES)]:
        v = np.array([fn(d[s]['mae']) for s in seeds]); w = np.array([fn(b[s]['mae']) for s in seeds])
        diff = v - w
        rows.append(dict(kind=kind, context=ctx, variant=var, scope=scope, n_seeds=len(seeds),
                         base_mean=w.mean(), base_sd=w.std(ddof=1) if len(w) > 1 else np.nan,
                         variant_mean=v.mean(), variant_sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                         delta_mean=diff.mean(), delta_sd=diff.std(ddof=1) if len(diff) > 1 else np.nan,
                         delta_pct=100 * diff.mean() / w.mean(), seeds_improved=int((diff < 0).sum())))
summ = pd.DataFrame(rows); summ.to_csv(os.path.join(OUT, 'variant_vs_base_summary.csv'), index=False, float_format='%.6f')
print(summ[summ.scope.isin(['grand_mean32', 'taxis_holdout_mean32'])].round(5).to_string(index=False))

# %% where do gains occur? per-neuron groups defined from the BASE model (seed mean), 8 training conditions
D = os.path.join(data.RAW, 'derived')
stats = pd.read_csv(os.path.join(D, 'stats_raw.csv')); parcel = np.load(os.path.join(D, 'region_id.npy')).astype(int)
def neuron_err(d, conds=TR): return np.mean([d[s]['per_neuron'][conds].mean(axis=(0, 1)) for s in d], axis=0)
group_rows = []
for (kind, ctx, var), d in sorted(runs.items()):
    if var == 'base' or (kind, ctx, 'base') not in runs: continue
    b = runs[(kind, ctx, 'base')]; seeds = sorted(set(d) & set(b))
    if not seeds: continue
    eb = neuron_err({s: b[s] for s in seeds})
    groups = {'worst 5% (base error)': eb >= np.quantile(eb, 0.95), 'other 95%': eb < np.quantile(eb, 0.95),
              'top decile of stimulus locking': stats.stim_locking.to_numpy() >= stats.stim_locking.quantile(0.9),
              'bottom half of stimulus locking': stats.stim_locking.to_numpy() <= stats.stim_locking.median(),
              'top decile of activity SD': stats['std'].to_numpy() >= stats['std'].quantile(0.9),
              'bottom decile of activity SD': stats['std'].to_numpy() <= stats['std'].quantile(0.1)}
    for k in range(8): groups[f'parcel {k}'] = parcel == k
    for gname, mask in groups.items():
        dd = np.array([(d[s]['per_neuron'][TR].mean(axis=(0, 1)) - b[s]['per_neuron'][TR].mean(axis=(0, 1)))[mask].mean() for s in seeds])
        base_level = np.array([b[s]['per_neuron'][TR].mean(axis=(0, 1))[mask].mean() for s in seeds])
        group_rows.append(dict(kind=kind, context=ctx, variant=var, group=gname, n_neurons=int(mask.sum()), n_seeds=len(seeds),
                               base_mae=base_level.mean(), delta_mean=dd.mean(), delta_sd=dd.std(ddof=1) if len(dd) > 1 else np.nan,
                               delta_pct=100 * dd.mean() / base_level.mean(), seeds_improved=int((dd < 0).sum())))
grp = pd.DataFrame(group_rows); grp.to_csv(os.path.join(OUT, 'variant_vs_base_by_neuron_group.csv'), index=False, float_format='%.6f')

# %% Fig 6: grand-average change versus base model, per variant (points = seeds)
def fig6():
    combos = sorted({(k, c) for (k, c, v) in runs if v != 'base' and (k, c, 'base') in runs})
    fig, axes = plt.subplots(1, len(combos), figsize=(3.6 * len(combos), 3.5), squeeze=False)
    KIND = {'linear': 'Linear', 'tsmixer': 'TSMixer'}
    n_rows = max(int(summ[(summ.kind == k) & (summ.context == c) & (summ.scope == 'grand_mean32')].shape[0]) for k, c in combos)
    for ax, (kind, ctx) in zip(axes[0], combos):
        sub = summ[(summ.kind == kind) & (summ.context == ctx) & (summ.scope == 'grand_mean32')].copy()
        sub['order'] = sub.delta_pct; sub = sub.sort_values('order', ascending=False)
        for i, r in enumerate(sub.itertuples()):
            d, b = runs[(kind, ctx, r.variant)], runs[(kind, ctx, 'base')]
            seeds = sorted(set(d) & set(b))
            pts = [100 * (grand(d[s]['mae']).mean() - grand(b[s]['mae']).mean()) / grand(b[s]['mae']).mean() for s in seeds]
            ax.plot(pts, [i] * len(pts), 'o', color=OKABE['blue'], ms=3, alpha=0.7)
            ax.plot([r.delta_pct], [i], '|', color='k', ms=10, mew=1.5)
            tx = summ[(summ.kind == kind) & (summ.context == ctx) & (summ.variant == r.variant) & (summ.scope == 'taxis_holdout_mean32')]
            if len(tx): ax.plot([float(tx.delta_pct.iloc[0])], [i], 's', mfc='none', mec=OKABE['verm'], ms=5, mew=1.1)
        ax.axvline(0, color='k', lw=0.6); ax.set_yticks(range(len(sub))); ax.set_yticklabels([VARIANT_LABEL.get(v, v) + f' (n={int(n)})' for v, n in zip(sub.variant, sub.n_seeds)])
        ax.set_xlabel('change in grand-average MAE vs base model (%)\n(negative = better)')
        ax.set_ylim(-0.6, n_rows - 0.4)
        ax.set_title(f'{KIND[kind]}, C={ctx}')
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker='o', ls='', color=OKABE['blue'], ms=3, alpha=0.7), Line2D([], [], marker='|', ls='', color='k', ms=10, mew=1.5),
                Line2D([], [], marker='s', ls='', mfc='none', mec=OKABE['verm'], ms=5, mew=1.1)],
               ['grand average, one seed', 'grand average, mean of seeds', 'held-out taxis, mean of seeds'], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    letter(axes[0, 0], 'a', dx=-0.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG, 'fig6_intervention_gains.png')); plt.close(fig)
fig6(); print('fig6 done')

# %% Fig 7: where do the gains occur? horizon, condition, neuron group (Linear, C=4)
STIM = np.load(os.path.join(RUNS, 'stimulus_c4.npz'))['mae']      # stimulus baseline (official), (9, 32)
def fig7(kind='linear', ctx=4):
    base = runs[(kind, ctx, 'base')]
    variants = [v for v in ['S', 'P', 'A', 'SxA', 'SxP', 'ALL', 'base_regions'] if (kind, ctx, v) in runs]
    cols = {'S': OKABE['green'], 'P': OKABE['purple'], 'A': OKABE['orange'], 'SxA': OKABE['verm'], 'SxP': OKABE['yellow'],
            'ALL': OKABE['black'], 'base_regions': OKABE['sky']}
    fig = plt.figure(figsize=(7.2, 7.6)); gs = fig.add_gridspec(3, 2, hspace=0.55, wspace=0.75, height_ratios=[1, 1, 0.9])
    steps = np.arange(1, 33)
    ax = fig.add_subplot(gs[0, 0]); letter(ax, 'a', dx=-0.25)
    for v in variants:
        d = runs[(kind, ctx, v)]; seeds = sorted(set(d) & set(base))
        c = np.array([100 * (grand(d[s]['mae']) / grand(base[s]['mae']) - 1) for s in seeds])
        ax.plot(steps, c.mean(0), color=cols[v], lw=1.3, label=VARIANT_LABEL[v] + f' (n={len(seeds)})')
        if len(seeds) > 1: ax.fill_between(steps, c.mean(0) - c.std(0, ddof=1), c.mean(0) + c.std(0, ddof=1), color=cols[v], alpha=0.2, lw=0)
    ax.axhline(0, color='k', lw=0.6); ax.set_xlabel('steps ahead'); ax.set_ylabel('change in grand-average MAE (%)'); ax.set_title(f'{kind.capitalize() if kind != "tsmixer" else "TSMixer"}, C={ctx}: covariate variants')
    hh, ll = ax.get_legend_handles_labels()
    ax2 = fig.add_subplot(gs[0, 1]); ax2.axis('off'); ax2.legend(hh, ll, frameon=False, fontsize=7, loc='center left', handlelength=1.5)
    ax = fig.add_subplot(gs[1, :]); letter(ax, 'b', dx=-0.06)
    A = np.array([[100 * np.mean([(runs[(kind, ctx, v)][s]['mae'][c].mean() / base[s]['mae'][c].mean() - 1) for s in sorted(set(runs[(kind, ctx, v)]) & set(base))]) for c in range(9)] for v in variants])
    lim = max(abs(A).max(), 1)
    im = ax.imshow(A, cmap='RdBu_r', norm=mpl.colors.TwoSlopeNorm(0, -lim, lim), aspect='auto')
    ax.set_xticks(range(9)); ax.set_xticklabels([n + (' (held out)' if i in HO else '') for i, n in enumerate(NAMES)], rotation=30, ha='right', fontsize=7)
    ax.set_yticks(range(len(variants))); ax.set_yticklabels([VARIANT_LABEL[v] for v in variants], fontsize=7)
    for i in range(A.shape[0]):
        for j in range(9): ax.text(j, i, f'{A[i, j]:.1f}', ha='center', va='center', fontsize=6, color='w' if abs(A[i, j]) > 0.55 * lim else 'k')
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02); cb.set_label('change in MAE\nvs base (%)', fontsize=7)
    ax = fig.add_subplot(gs[2, :]); letter(ax, 'c', dx=-0.06)
    gnames = ['worst 5% (base error)', 'other 95%', 'top decile of stimulus locking', 'bottom half of stimulus locking', 'top decile of activity SD', 'bottom decile of activity SD']
    glabels = ['worst 5%\nof neurons\n(by base MAE)', 'other 95%', 'top 10%\nstimulus\nlocking', 'bottom 50%\nstimulus\nlocking', 'top 10%\nactivity SD', 'bottom 10%\nactivity SD']
    sub = grp[(grp.kind == kind) & (grp.context == ctx) & grp.group.isin(gnames)]
    w = 0.8 / max(len(variants), 1)
    for k, v in enumerate(variants):
        y = [sub[(sub.variant == v) & (sub.group == g)].delta_pct.mean() for g in gnames]
        ax.bar(np.arange(len(gnames)) + k * w, y, width=w, color=cols[v])
    ax.axhline(0, color='k', lw=0.6); ax.set_xticks(np.arange(len(gnames)) + 0.4 - w / 2); ax.set_xticklabels(glabels, fontsize=7)
    ax.set_ylabel('change in MAE vs base (%)')
    fig.savefig(os.path.join(FIG, 'fig7_where_gains_occur.png')); plt.close(fig)

# gap to the stimulus baseline: fraction of (base - stimulus baseline) closed per condition
gaps = []
for v in [x for x in ['S', 'P', 'A', 'SxA', 'SxP', 'ALL', 'base_regions'] if ('linear', 4, x) in runs]:
    d, b = runs[('linear', 4, v)], runs[('linear', 4, 'base')]; seeds = sorted(set(d) & set(b))
    for c, n in enumerate(NAMES):
        base_c = np.mean([b[s]['mae'][c].mean() for s in seeds]); var_c = np.mean([d[s]['mae'][c].mean() for s in seeds])
        gaps.append(dict(variant=v, condition=n, base=base_c, variant_mae=var_c, stimulus_baseline=STIM[c].mean(),
                         stimulus_baseline_better=STIM[c].mean() < base_c,
                         gap_closed=(base_c - var_c) / (base_c - STIM[c].mean()) if STIM[c].mean() < base_c else np.nan))
pd.DataFrame(gaps).to_csv(os.path.join(OUT, 'gap_to_stimulus_baseline.csv'), index=False, float_format='%.5f')
if ('linear', 4, 'base') in runs: fig7(); print('fig7 done')
