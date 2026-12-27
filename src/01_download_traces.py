# %% [markdown]
# ZAPBench trace download (activity traces only, no volumes).
# Downloads the 16 x 141 raw float32 zarr3 chunks of
#   gs://zapbench-release/volumes/20240930/traces/   (~2.4 GB)
# through the public bucket-qualified HTTPS endpoint and assembles them into a
# time-major float32 memmap data/raw/traces_f32.npy  with shape (7879, 71721).
# Also fetches the small covariate / metadata files. Resumable: re-run safely.

# %% imports
import json, os, sys, time, urllib.request, concurrent.futures as cf
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')) if '__file__' in globals() else os.getcwd()
RAW = os.environ.get('ZB_DATA_DIR') or os.path.join(ROOT, 'data', 'raw')
BASE = 'https://zapbench-release.storage.googleapis.com/volumes/20240930/'
T, F, CT, CF = 7879, 71721, 512, 512
os.makedirs(RAW, exist_ok=True)

def fetch(url, tries=6):
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception as e:
            if k == tries - 1: raise
            time.sleep(2 * (k + 1))

# %% traces
out = os.path.join(RAW, 'traces_f32.npy')
done_file = os.path.join(RAW, 'traces_chunks_done.json')
done = set(json.load(open(done_file))) if os.path.exists(done_file) else set()
mode = 'r+' if os.path.exists(out) else 'w+'
mm = np.lib.format.open_memmap(out, mode=mode, dtype=np.float32, shape=(T, F))
nt, nf = -(-T // CT), -(-F // CF)
jobs = [(i, j) for i in range(nt) for j in range(nf) if f'{i}/{j}' not in done]
print(f'{len(jobs)} chunks to fetch of {nt*nf}', flush=True)

def get_chunk(ij):
    i, j = ij
    b = fetch(BASE + f'traces/c/{i}/{j}')
    a = np.frombuffer(b, dtype='<f4').reshape(CT, CF)
    t0, f0 = i * CT, j * CF
    t1, f1 = min(T, t0 + CT), min(F, f0 + CF)
    mm[t0:t1, f0:f1] = a[:t1 - t0, :f1 - f0]
    return f'{i}/{j}'

t_start = time.time(); n = 0
with cf.ThreadPoolExecutor(12) as ex:
    for key in ex.map(get_chunk, jobs):
        done.add(key); n += 1
        if n % 100 == 0:
            json.dump(sorted(done), open(done_file, 'w'))
            print(f'{n}/{len(jobs)} chunks, {time.time()-t_start:.0f}s', flush=True)
mm.flush(); json.dump(sorted(done), open(done_file, 'w'))
print('traces done', mm.shape, flush=True)
