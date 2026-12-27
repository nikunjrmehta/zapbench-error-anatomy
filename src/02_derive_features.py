# %% [markdown]
# Derive static neuron descriptors from TRAINING-split data only (no test leakage), plus spatial parcels.
# Outputs (data/raw/derived/):
#   stats_raw.csv   raw per-neuron activity statistics (used for analysis)
#   z_stats.npy     rank-Gaussianized, standardized statistics (covariate input)
#   z_pos.npy       static position covariate (official sine-cosine position embedding, standardized)
#   region_id.npy   spatial parcel id per neuron (k-means on centroids; NOT anatomical labels)
#   centroids.npy   (71721, 3) centered centroids from the official dataframe_centroids.json

# %% imports
import json, os, sys
import numpy as np, pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.special import ndtri
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb import constants, data, splits

OUT = os.path.join(data.RAW, 'derived'); os.makedirs(OUT, exist_ok=True)
X = data.load_traces()
T, F = X.shape
S = np.load(os.path.join(data.RAW, 'stimuli_features.npy')).astype(np.float64)

# %% training-split time indices per condition (official split)
segs = []
for c in constants.CONDITIONS_TRAIN:
    lo, hi = splits.adjust_condition_bounds_for_split('train', *splits.get_condition_bounds(c), num_timesteps_context=4)
    segs.append((c, lo, hi))
print([(constants.CONDITION_NAMES[c], lo, hi) for c, lo, hi in segs])
idx = np.concatenate([np.arange(lo, hi) for _, lo, hi in segs])
cond_of = np.concatenate([np.full(hi - lo, c) for c, lo, hi in segs])
Sg = S[idx]
# within-condition centered stimulus features (for stimulus locking) and condition indicator
Sw = Sg.copy()
for c, _, _ in segs:
    m = cond_of == c
    Sw[m] -= Sw[m].mean(0)
Zc = np.stack([(cond_of == c).astype(np.float64) for c, _, _ in segs], 1)  # condition one-hots
lam = 1e-6 * len(idx)
def ridge_proj(Z):
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    return np.linalg.solve(A, Z.T)           # (k, n)
Pw = ridge_proj(Sw)                          # within-condition stimulus regression
Pc = ridge_proj(Zc)                          # condition-mean regression

# %% per-neuron statistics over neuron chunks
cols = ['mean', 'std', 'rho1', 'tau', 'roughness', 'cond_var_frac', 'stim_locking']
res = np.zeros((F, len(cols)), np.float64)
CH = 4096
for f0 in range(0, F, CH):
    Y = np.asarray(X[:, f0:f0 + CH], dtype=np.float64)
    Yg = Y[idx]
    mu = Yg.mean(0); Yc = Yg - mu
    sst = (Yc ** 2).sum(0); sd = np.sqrt(sst / len(idx))
    num = np.zeros(Yc.shape[1]); den = np.zeros(Yc.shape[1]); rough = np.zeros(Yc.shape[1]); cnt = 0
    for c, lo, hi in segs:
        seg = Yg[cond_of == c] - mu
        num += (seg[:-1] * seg[1:]).sum(0); den += (seg[:-1] ** 2).sum(0)
        rough += np.abs(np.diff(Yg[cond_of == c], axis=0)).sum(0); cnt += len(seg) - 1
    rho = num / np.maximum(den, 1e-12)
    tau = -1.0 / np.log(np.clip(rho, 0.05, 0.999))
    # condition-mean explained variance
    Ycc = Yc.copy()
    fit_c = Zc @ (Pc @ Yc)
    cvf = (fit_c ** 2).sum(0) / np.maximum(sst, 1e-12)
    # within-condition stimulus locking: regress within-condition-centered Y on within-centered S
    Yw = Yc - fit_c
    ssw = (Yw ** 2).sum(0)
    fit_w = Sw @ (Pw @ Yw)
    sl = (fit_w ** 2).sum(0) / np.maximum(sst, 1e-12)   # fraction of TOTAL train variance explained within conditions
    res[f0:f0 + CH] = np.stack([mu, sd, rho, tau, rough / cnt / np.maximum(sd, 1e-9), cvf, sl], 1)
    print(f0, flush=True)
df = pd.DataFrame(res, columns=cols); df.insert(0, 'neuron', np.arange(F))
df.to_csv(os.path.join(OUT, 'stats_raw.csv'), index=False)
print(df.describe().T.round(4))

# %% rank-Gaussian transform -> covariate input z_stats
def rankgauss(v):
    r = rankdata(v, method='average')
    return ndtri((r - 0.5) / len(v))
zs = np.stack([rankgauss(res[:, j]) for j in [0, 1, 3, 4, 5, 6]], 1).astype(np.float32)
np.save(os.path.join(OUT, 'z_stats.npy'), zs)

# %% spatial parcels and positions
cen = pd.DataFrame(json.load(open(os.path.join(data.REF, 'volumes', '20240930', 'segmentation', 'dataframe_centroids.json'))))
cen = cen.sort_values('label').reset_index(drop=True)
C3 = cen[['centroid_x', 'centroid_y', 'centroid_z']].to_numpy(np.float32)
np.save(os.path.join(OUT, 'centroids.npy'), C3)
Cn = (C3 - C3.mean(0)) / C3.std(0)
best = None
for seed in range(5):
    cen_k, lab = kmeans2(Cn, 8, minit='++', seed=seed)
    inertia = ((Cn - cen_k[lab]) ** 2).sum()
    if best is None or inertia < best[0]: best = (inertia, lab)
lab = best[1]
# order parcels along the longest axis (y) for reproducible numbering
order = np.argsort([C3[lab == k, 1].mean() for k in range(8)])
remap = np.zeros(8, int); remap[order] = np.arange(8)
np.save(os.path.join(OUT, 'region_id.npy'), remap[lab].astype(np.int16))
print('parcel sizes', np.bincount(remap[lab]))

pe_path = os.path.join(data.RAW, 'position_embedding.npy')
if os.path.exists(pe_path):
    pe = np.load(pe_path)
    keep = pe.std(0) > 1e-6
    zp = ((pe[:, keep] - pe[:, keep].mean(0)) / pe[:, keep].std(0)).astype(np.float32)
    print('position embedding', pe.shape, 'kept dims', int(keep.sum()))
else:
    print('official position embedding missing; using normalized centroids'); zp = Cn.astype(np.float32)
np.save(os.path.join(OUT, 'z_pos.npy'), zp)
print('done', flush=True)
