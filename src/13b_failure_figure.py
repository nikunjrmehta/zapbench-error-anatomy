# %% [markdown]
# Figure 10 and summary table for Phase 5 (why do the worst 5% of neurons fail?). Reads results/failure/*.csv written by 13_failure_tests.py.
# Bars: mean over the 3 Linear C=4 seeds, error bars = SD over seeds; diamonds: TSMixer C=4 (seed 0 only).
# Outputs: figures/fig10_why_worst5_fail.png, results/failure/summary_failure_tests.csv

# %% imports and style
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import data

ROOT = data.ROOT; D = os.path.join(ROOT, 'results', 'failure'); FIG = os.path.join(ROOT, 'figures')
mpl.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'normal',
                     'axes.titlelocation': 'left', 'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'font.family': 'DejaVu Sans', 'axes.linewidth': 0.6})
LIN, TSM = 'linear_c4_base', 'tsmixer_c4_base'
GROUPS = ['worst 5%', 'top-SD decile, not worst', 'random']
LABEL = {'worst 5%': 'worst 5%', 'top-SD decile, not worst': 'same amplitude,\nnot worst', 'random': 'random'}
COL = {'worst 5%': '#D55E00', 'top-SD decile, not worst': '#0072B2', 'random': '#7f7f7f'}
def rd(name, m): return pd.read_csv(os.path.join(D, f'{name}_{m}.csv'))

sh_l, sh_t = rd('shared_error_mode', LIN), rd('shared_error_mode', TSM)
tr_l, tr_t = rd('residual_predictability_transfer', LIN), rd('residual_predictability_transfer', TSM)
ds_l, ds_t = rd('residual_correlation_vs_distance', LIN), rd('residual_correlation_vs_distance', TSM)
nh_l, nh_t = rd('noise_headroom', LIN), rd('noise_headroom', TSM)

def seed_stats(df, col, keys):
    g = df.groupby(keys + ['seed'])[col].mean().groupby(keys)
    return g.mean(), g.std()

fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6)); fig.subplots_adjust(hspace=0.55, wspace=0.35)
w = 0.26

# a: dominant shared mode of the residuals
ax = axs[0, 0]; raw_l, raw_t = sh_l[sh_l.residuals == 'raw'], sh_t[sh_t.residuals == 'raw']
m, s = seed_stats(raw_l, 'top1_share', ['step', 'group']); mt = raw_t.groupby(['step', 'group']).top1_share.mean()
for i, g in enumerate(GROUPS):
    x = np.arange(3) + (i - 1) * w
    ax.bar(x, [m[(h, g)] for h in (1, 8, 32)], w, yerr=[s[(h, g)] for h in (1, 8, 32)], color=COL[g], label=LABEL[g].replace('\n', ' '), error_kw=dict(lw=0.6, capsize=1.5))
    ax.plot(x, [mt[(h, g)] for h in (1, 8, 32)], 'kD', ms=3)
ax.set_xticks(range(3)); ax.set_xticklabels(['step 1', 'step 8', 'step 32']); ax.set_ylabel('variance share of the leading\nresidual mode (800 neurons)')
ax.set_title('a  Shared structure in the residuals', loc='left'); ax.legend(frameon=False, loc='upper left', fontsize=6.5)

# b: residual correlation versus distance (step 32)
ax = axs[0, 1]; lab = ['<25', '25-50', '50-100', '100-200', '>200']
dm, dsd = seed_stats(ds_l, 'mean_pair_corr', ['group', 'dist_lo']); dt = ds_t.groupby(['group', 'dist_lo']).mean_pair_corr.mean()
los = sorted(ds_l.dist_lo.unique())
for g in GROUPS:
    ax.errorbar(range(5), [dm[(g, l)] for l in los], yerr=[dsd[(g, l)] for l in los], color=COL[g], marker='o', ms=3, lw=1, capsize=1.5, label=LABEL[g].replace('\n', ' '))
    ax.plot(range(5), [dt[(g, l)] for l in los], color=COL[g], marker='D', ms=2.5, lw=0, mfc='none')
ax.set_xticks(range(5)); ax.set_xticklabels(lab); ax.set_xlabel('distance between neuron centroids (data units)'); ax.set_ylabel('mean residual correlation')
ax.set_title('b  Residual correlation by distance (step 32)', loc='left'); ax.legend(handles=[plt.Line2D([], [], color='k', marker='D', ms=3, lw=0, label='TSMixer C=4'), plt.Line2D([], [], color='k', marker='o', ms=3, lw=1, label='Linear C=4')], frameon=False, loc='upper right', fontsize=6.5)

# c: held-out predictability of the residual (train windows -> test windows), ridge 100
ax = axs[1, 0]; FEATS = ['stimulus', 'population state', 'both']; step = 32
t_l = tr_l[(tr_l.ridge_lambda == 100) & (tr_l.step == step)]; t_t = tr_t[(tr_t.ridge_lambda == 100) & (tr_t.step == step)]
m, s = seed_stats(t_l, 'mean_r2', ['group', 'features']); mt = t_t.groupby(['group', 'features']).mean_r2.mean()
for i, g in enumerate(GROUPS):
    x = np.arange(3) + (i - 1) * w
    ax.bar(x, [m[(g, f)] for f in FEATS], w, yerr=[s[(g, f)] for f in FEATS], color=COL[g], error_kw=dict(lw=0.6, capsize=1.5))
    ax.plot(x, [mt[(g, f)] for f in FEATS], 'kD', ms=3)
    ax.plot([x[1] - w / 2, x[1] + w / 2], [m[(g, 'population state (shuffled train windows)')]] * 2, color='k', lw=0.8, ls=':')
ax.set_xticks(range(3)); ax.set_xticklabels(['stimulus', 'population\nstate', 'both']); ax.set_ylabel('held-out R$^2$ of the residual\n(variance explained)')
ax.set_title('c  Predictable part of the residual (step 32)', loc='left'); ax.axhline(0, color='k', lw=0.4)

# d: noise headroom and horizon growth
ax = axs[1, 1]
for j, (col, ttl) in enumerate([('median_ratio_step1_over_proxy', 'step-1 error / noise proxy'), ('median_ratio_step32_over_step1', 'step-32 error / step-1 error')]):
    for i, g in enumerate(GROUPS):
        x = j + (i - 1) * w
        ax.bar(x, nh_l.set_index('group').loc[g, col], w, color=COL[g]); ax.plot(x, nh_t.set_index('group').loc[g, col], 'kD', ms=3)
ax.set_xticks([0, 1]); ax.set_xticklabels(['step-1 error /\nnoise proxy', 'step-32 error /\nstep-1 error']); ax.set_ylabel('median ratio over neurons'); ax.axhline(1, color='k', lw=0.4)
ax.set_title('d  Noise proxy and horizon growth', loc='left')
fig.savefig(os.path.join(FIG, 'fig10_why_worst5_fail.png')); plt.close(fig)

# %% summary table (every number quoted in the text comes from here)
rows = []
for name, sh, tr, nh in (('Linear C=4 (3 seeds)', sh_l, tr_l, nh_l), ('TSMixer C=4 (seed 0)', sh_t, tr_t, nh_t)):
    for g in GROUPS:
        r = dict(model=name, group=g)
        for h in (1, 8, 32):
            a = sh[(sh.residuals == 'raw') & (sh.step == h) & (sh.group == g)]
            r[f'top1_share_step{h}'] = a.top1_share.mean(); r[f'mean_pair_corr_step{h}'] = a.mean_pair_corr.mean()
            for f in ('stimulus', 'population state', 'both', 'population state (shuffled train windows)'):
                b = tr[(tr.ridge_lambda == 100) & (tr.step == h) & (tr.group == g) & (tr.features == f)]
                key = f"r2_{f.replace(' ', '_').replace('(', '').replace(')', '')}_step{h}"
                r[key] = b.mean_r2.mean(); r[key + '_sd_over_seeds'] = b.mean_r2.std() if len(b) > 1 else np.nan
        n = nh.set_index('group').loc[g]
        r.update(median_step1_over_noise_proxy=n.median_ratio_step1_over_proxy, median_step32_over_step1=n.median_ratio_step32_over_step1)
        rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(D, 'summary_failure_tests.csv'), index=False, float_format='%.4f')
print('saved figure and summary')
