# %% [markdown]
# Download the remaining small ZAPBench pieces needed for covariates (no volumes):
#   stimuli_features (7879 x 26 float32, blosc-zstd zarr v2)       ~1 MB
#   position_embedding (71721 x 192 float32, blosc-zstd zarr v2)   ~12 MB
#   stimulus_evoked_response (7879 x 71721 float32, zarr3 raw)     ~2.4 GB (needed for the official Stimulus baseline)
# Resumable.

# %% imports
import json, os, time, urllib.request, concurrent.futures as cf
import numpy as np
import numcodecs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')) if '__file__' in globals() else os.getcwd()
RAW = os.path.join(ROOT, 'data', 'raw')
BASE = 'https://zapbench-release.storage.googleapis.com/volumes/20240930/'
os.makedirs(RAW, exist_ok=True)
codec = numcodecs.Blosc()

def fetch(url, tries=6):
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception:
            if k == tries - 1: raise
            time.sleep(2 * (k + 1))

# %% zarr v2 arrays with one row per chunk: stimuli_features, position_embedding
def get_rows(name, n_rows, n_cols):
    out_path = os.path.join(RAW, f'{name}.npy')
    if os.path.exists(out_path):
        print(name, 'exists'); return
    arr = np.zeros((n_rows, n_cols), np.float32)
    def one(i):
        b = fetch(BASE + f'{name}/{i}.0')
        return i, np.frombuffer(codec.decode(b), dtype='<f4')
    with cf.ThreadPoolExecutor(48) as ex:
        for k, (i, row) in enumerate(ex.map(one, range(n_rows))):
            arr[i] = row
            if k % 10000 == 0: print(name, k, flush=True)
    np.save(out_path, arr)
    print(name, arr.shape, 'saved', flush=True)

get_rows('stimuli_features', 7879, 26)

# %% stimulus_evoked_response (zarr3, raw float32 chunks 512x512) -> memmap
T, F, CT, CF = 7879, 71721, 512, 512
out = os.path.join(RAW, 'stimulus_evoked_response_f32.npy')
done_file = os.path.join(RAW, 'ser_chunks_done.json')
done = set(json.load(open(done_file))) if os.path.exists(done_file) else set()
mm = np.lib.format.open_memmap(out, mode='r+' if os.path.exists(out) else 'w+', dtype=np.float32, shape=(T, F))
nt, nf = -(-T // CT), -(-F // CF)
jobs = [(i, j) for i in range(nt) for j in range(nf) if f'{i}/{j}' not in done]
print(len(jobs), 'chunks to fetch', flush=True)
def get_chunk(ij):
    i, j = ij
    a = np.frombuffer(fetch(BASE + f'stimulus_evoked_response/c/{i}/{j}'), dtype='<f4').reshape(CT, CF)
    t0, f0 = i * CT, j * CF
    t1, f1 = min(T, t0 + CT), min(F, f0 + CF)
    mm[t0:t1, f0:f1] = a[:t1 - t0, :f1 - f0]
    return f'{i}/{j}'
t_start = time.time(); n = 0
with cf.ThreadPoolExecutor(12) as ex:
    for key in ex.map(get_chunk, jobs):
        done.add(key); n += 1
        if n % 200 == 0:
            json.dump(sorted(done), open(done_file, 'w')); print(n, len(jobs), f'{time.time()-t_start:.0f}s', flush=True)
mm.flush(); json.dump(sorted(done), open(done_file, 'w'))
print('stimulus_evoked_response done', mm.shape, flush=True)

# %% position embedding last (71,721 tiny files)
get_rows('position_embedding', 71721, 192)
