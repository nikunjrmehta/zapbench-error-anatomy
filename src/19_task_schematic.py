# %% [markdown]
# Figure for the Introduction: the forecasting task in biological context.
#   (a) the nine stimulus conditions along the two-hour recording with the official train/validation/test split of each condition
#   (b) one illustrative segment (rotation condition): the stimulus, the mean activity of the 20 neurons whose activity follows the stimulus most closely
#       in that segment (selected for illustration only, not an analysis), and the lengths of the short context (C=4), long context (C=256) and
#       horizon (H=32) drawn to scale at one forecast origin.
# Output: figures/fig12_task_and_conditions.png and results/task_schematic_numbers.csv (durations used in Table S1 of the manuscript)
# Reads: data/raw traces and stimulus features (already downloaded by 01 and 01b). Uses official split boundaries (zb.splits).

# %% imports
import os, sys
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import constants, data, splits

ROOT = data.ROOT
FIG = os.path.join(ROOT, 'figures'); os.makedirs(FIG, exist_ok=True)
OUT = os.path.join(ROOT, 'results'); os.makedirs(OUT, exist_ok=True)
STEP_S = 0.914                      # seconds per volume (914 ms)
NAMES = constants.CONDITION_NAMES
mpl.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
                     'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.6})
# Okabe-Ito colors
COL = ['#E69F00', '#56B4E9', '#009E73', '#D55E00', '#0072B2', '#CC79A7', '#999999', '#F0E442', '#000000']

# %% split boundaries and durations
rows = []
for c in range(9):
    lo, hi = splits.get_condition_bounds(c)
    if c in constants.CONDITIONS_HOLDOUT:
        sp = {'test': splits.adjust_condition_bounds_for_split('test_holdout', lo, hi, num_timesteps_context=4)}
    else:
        sp = {k: splits.adjust_condition_bounds_for_split(k, lo, hi, num_timesteps_context=4) for k in ('train', 'val', 'test')}
    rows.append(dict(condition=NAMES[c], index=c, first_step=lo, end_step=hi, steps=hi - lo, minutes=(hi - lo) * STEP_S / 60,
                     train=str(sp.get('train', '')), val=str(sp.get('val', '')), test=str(sp['test']), held_out=c in constants.CONDITIONS_HOLDOUT))
tab = pd.DataFrame(rows); tab.to_csv(os.path.join(OUT, 'task_schematic_numbers.csv'), index=False, float_format='%.4f')
print(tab[['condition', 'steps', 'minutes', 'held_out']].round(1).to_string(index=False))

# %% panel b data: rotation condition, stimulus-following neurons (illustration)
X = data.load_traces(); S = np.load(os.path.join(data.RAW, 'stimuli_features.npy')).astype(np.float64)
c_ex = NAMES.index('rotation'); lo, hi = splits.get_condition_bounds(c_ex)
seg_S = S[lo:hi]; var = seg_S.std(0)
dims = [d for d in range(S.shape[1]) if var[d] > 1e-6]
print('stimulus dimensions varying in the rotation condition:', dims)
d_stim = dims[0]
stim = seg_S[:, d_stim]
corr = np.zeros(X.shape[1])
for f0 in range(0, X.shape[1], 8192):
    Y = np.asarray(X[lo:hi, f0:f0 + 8192], dtype=np.float64); Y = Y - Y.mean(0)
    s = stim - stim.mean()
    corr[f0:f0 + Y.shape[1]] = (Y * s[:, None]).sum(0) / (np.sqrt((Y ** 2).sum(0) * (s ** 2).sum()) + 1e-12)
top = np.argsort(-np.abs(corr))[:20]
Yt = np.asarray(X[lo:hi][:, top], dtype=np.float64)
Yt = (Yt - Yt.mean(0)) / (Yt.std(0) + 1e-12) * np.sign(corr[top])
trace = Yt.mean(1)
print('rotation segment', lo, hi, 'selected neurons', top[:5], 'correlations', np.round(corr[top][:5], 2))

# %% figure
fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.6], hspace=0.5, left=0.07, right=0.99, top=0.96, bottom=0.09)
ax = fig.add_subplot(gs[0])
for c, r in tab.iterrows():
    x0, x1 = r.first_step * STEP_S / 60, r.end_step * STEP_S / 60
    ax.add_patch(Rectangle((x0, 0.15), x1 - x0, 0.7, facecolor=COL[c], alpha=0.35 if not r.held_out else 0.15, edgecolor='k', lw=0.4))
    if not r.held_out:   # darker train part, lighter val and test parts (official 70/10/20 split)
        tr0, tr1 = eval(r.train); te0, te1 = eval(r.test)
        ax.add_patch(Rectangle((tr0 * STEP_S / 60, 0.15), (tr1 - tr0) * STEP_S / 60, 0.7, facecolor=COL[c], alpha=0.75, edgecolor='none'))
        ax.add_patch(Rectangle((te0 * STEP_S / 60, 0.15), (te1 - te0) * STEP_S / 60, 0.7, facecolor='white', alpha=0.55, edgecolor='none', hatch='////', lw=0))
    else:
        ax.add_patch(Rectangle((x0, 0.15), x1 - x0, 0.7, facecolor='none', edgecolor='k', lw=0.8, hatch='xxxx'))
    ax.text((x0 + x1) / 2, 1.0 if c % 2 == 0 else 1.22, r.condition + ('*' if r.held_out else ''), ha='center', va='bottom', fontsize=7, clip_on=False)
    ax.plot([(x0 + x1) / 2] * 2, [0.85, 1.0 if c % 2 == 0 else 1.22], color='k', lw=0.4, clip_on=False)
ax.set_xlim(0, STEP_S * 7879 / 60); ax.set_ylim(0, 1); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('time in recording (min)')
ax.set_title('a  Nine stimulus conditions and the official split (* held out)', pad=44)

ax = fig.add_subplot(gs[1])
t = np.arange(hi - lo) * STEP_S
t_end = 420.0
m = t <= t_end
ax.plot(t[m], 3.2 + 1.0 * stim[m] / max(1e-9, np.abs(stim).max()), color='k', lw=1.0, drawstyle='steps-mid')
ax.text(-4, 3.2, 'stimulus\n(rotation direction)', ha='right', va='center', fontsize=6.5)
ax.plot(t[m], trace[m] * 0.55, color=COL[4], lw=1.2)
ax.text(-4, 0.0, 'mean activity of\n20 stimulus-following\nneurons (z-score)', ha='right', va='center', fontsize=6.5)
t0 = 330.0   # example forecast origin
for y, n_ctx, lab, col in [(-2.2, 256, 'long context C=256 (about 4 min)', COL[3]), (-3.2, 4, 'short context C=4 (about 4 s)', COL[1])]:
    ax.add_patch(Rectangle((t0 - n_ctx * STEP_S, y - 0.3), n_ctx * STEP_S, 0.6, facecolor=col, edgecolor='k', lw=0.4))
    ax.text(t0 - n_ctx * STEP_S - 3, y, lab, ha='right', va='center', fontsize=6.5)
ax.add_patch(Rectangle((t0, -2.7 - 0.3), 32 * STEP_S, 0.6, facecolor='#999999', edgecolor='k', lw=0.4))
ax.text(t0 + 32 * STEP_S + 3, -2.7, 'horizon H=32 (about 29 s)', ha='left', va='center', fontsize=6.5)
ax.axvline(t0, color='k', lw=0.6, ls=':')
ax.text(t0 + 2, 4.45, 'forecast origin', ha='left', va='bottom', fontsize=6.5)
ax.set_xlim(0, t_end); ax.set_ylim(-4.0, 4.6); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('time within the rotation condition (s)')
ax.set_title('b  Context and horizon drawn to scale, rotation condition', pad=14)
fig.savefig(os.path.join(FIG, 'fig12_task_and_conditions.png')); plt.close(fig)
print('saved figure')
