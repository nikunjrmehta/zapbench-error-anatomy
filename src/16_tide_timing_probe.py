# %% [markdown]
# GPU timing probe for TiDE (official configuration, future stimulus covariates only) (no test evaluation, nothing is saved to results/).
# Usage:  python src/16_tide_timing_probe.py            (uses JAX_DEFAULT_MATMUL_PRECISION if set)
#         JAX_DEFAULT_MATMUL_PRECISION=highest python src/16_tide_timing_probe.py
# It trains TiDE for 500 steps at C=256 and at C=4 and prints seconds/step and peak GPU memory, so the
# GPU-hour needs can be estimated before the long runs. Typical use: run once with default precision and once
# with 'highest' (full float32 matmuls, closest to the CPU runs) and compare.

# %% imports
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax
from zb import train as zt

# %% probe
print('devices', jax.devices(), '| matmul precision', os.environ.get('JAX_DEFAULT_MATMUL_PRECISION', 'default'), flush=True)
inp = zt.Inputs()
tag = os.environ.get('JAX_DEFAULT_MATMUL_PRECISION', 'default')
for kind, ctx in [('tide', 256), ('tide', 4)]:
    spec = zt.RunSpec(name=f'probe_{kind}_{ctx}', kind=kind, ctx=ctx, seed=0, max_steps=500)
    t0 = time.time()
    zt.train(spec, inp, os.path.join(os.environ.get('TMPDIR', '/tmp'), f'zb_probe_{tag}_{ctx}'), log=lambda m: print(m, flush=True))
    peak = jax.devices()[0].memory_stats().get('peak_bytes_in_use', 0) / 1e9
    print(f'RESULT {kind} C={ctx} precision={tag} wall={time.time()-t0:.0f}s (incl. 2 validations) peak_GPU_mem={peak:.1f} GB', flush=True)
