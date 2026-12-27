# %% [markdown]
# Is the memory-efficient TideFast numerically the same function as the official Tide (src/zb/models/tide.py)?
# Weights of an official Tide are initialized randomly, copied (sliced) into TideFast, and both are run on the same random inputs
# for context 4 and context 256 (small neuron count). The official configuration is the one of zapbench/ts_forecasting/configs/tide.py
# (past and static covariates ablated, future covariates on). Also checks that the initial parameter scales agree.
# Usage:  python src/14_tide_equivalence_test.py      Output: printed table and results/tide_equivalence_test.csv

# %% imports
import os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zb.models import tide, tide_fast
from zb import data

H, K, A, F, B = 32, 26, 192, 7, 3

def official_model():
    cfg = tide.TideConfig(ablate_future_covariates=False, ablate_past_covariates=True, ablate_past_timeseries=False, ablate_static_covariates=True,
                          activation='relu', encoder_decoder_num_hiddens=(128, 128), decoder_dim=32, dropout_prob=0.0, future_covariates_dim=32,
                          future_covariates_num_hidden=128, instance_norm=False, layer_norm=False, past_covariates_dim=32, past_covariates_num_hidden=128,
                          pred_len=H, temporal_decoder_num_hidden=128, use_residual=True)
    return tide.Tide(cfg)

def copy_weights(po, C):
    """Slice official parameters into the TideFast parameter tree."""
    fp0 = C + A + 32 * C
    P = lambda *path: (lambda d: d)(po)  # placeholder to keep the signature simple
    enc = po['StackedMLPResidual_0']['MLPResidual_0']; dec = po['StackedMLPResidual_1']['MLPResidual_0']
    fut = po['MLPResidual_1']; td = po['MLPResidual_2']
    out = {
        'fut_hidden': fut['Dense_0'], 'fut_out': fut['Dense_1'], 'fut_res': fut['Dense_2'],
        'enc_hid_ts': enc['Dense_0']['kernel'][:C], 'enc_hid_fp': enc['Dense_0']['kernel'][fp0:], 'enc_hid_bias': enc['Dense_0']['bias'],
        'enc_out': enc['Dense_1'],
        'enc_res_ts': enc['Dense_2']['kernel'][:C], 'enc_res_fp': enc['Dense_2']['kernel'][fp0:], 'enc_res_bias': enc['Dense_2']['bias'],
        'dec_hid': dec['Dense_0'], 'dec_out': dec['Dense_1'], 'dec_res': dec['Dense_2'],
        'tdec_hid': td['Dense_0']['kernel'], 'tdec_hid_bias': td['Dense_0']['bias'], 'tdec_out': td['Dense_1']['kernel'], 'tdec_out_bias': td['Dense_1']['bias'],
        'tdec_res': td['Dense_2']['kernel'], 'tdec_res_bias': td['Dense_2']['bias'],
        'lin_res': po['Dense_0'],
    }
    return out

rows = []
for C in (4, 256):
    rng = np.random.default_rng(C)
    x = jnp.asarray(rng.standard_normal((B, C, F)), jnp.float32)
    stat = jnp.asarray(rng.standard_normal((F, A)), jnp.float32)
    past = jnp.asarray(rng.uniform(-1, 1, (B, C, K)), jnp.float32); fut = jnp.asarray(rng.uniform(-1, 1, (B, H, K)), jnp.float32)
    om = official_model(); vo = om.init(jax.random.PRNGKey(0), x, stat, past, fut, train=False)['params']
    yo = om.apply({'params': vo}, x, stat, past, fut, train=False)
    fm = tide_fast.TideFast(ctx=C)
    s = jnp.concatenate([past[:, -min(C, 8):], fut], axis=1)        # layout of the training pipeline: n_past + H steps; only the last H are used
    vf0 = fm.init(jax.random.PRNGKey(1), x, s)['params']
    vf = jax.tree_util.tree_map(lambda a: a, copy_weights(vo, C))
    assert jax.tree_util.tree_structure(vf) == jax.tree_util.tree_structure(vf0), 'parameter trees differ'
    assert all(a.shape == b.shape for a, b in zip(jax.tree_util.tree_leaves(vf), jax.tree_util.tree_leaves(vf0))), 'parameter shapes differ'
    yf = fm.apply({'params': vf}, x, s)
    diff = float(jnp.abs(yo - yf).max())
    # chunked temporal decoder (chunk 3 with F=7 -> padding path) must give the same output and the same gradients as the unchunked one
    fc = tide_fast.TideFast(ctx=C, chunk=3)
    yc = fc.apply({'params': vf}, x, s); diff_chunk = float(jnp.abs(yf - yc).max())
    loss = lambda mod, prm: jnp.mean(jnp.abs(mod.apply({'params': prm}, x, s) - 0.1))
    g1 = jax.grad(lambda prm: loss(fm, prm))(vf); g2 = jax.grad(lambda prm: loss(fc, prm))(vf)
    diff_grad = max(float(jnp.abs(a - b).max()) for a, b in zip(jax.tree_util.tree_leaves(g1), jax.tree_util.tree_leaves(g2)))
    n_off = sum(p.size for p in jax.tree_util.tree_leaves(vo)); n_fast = sum(p.size for p in jax.tree_util.tree_leaves(vf0))
    # ablation really makes the official output independent of the static and past covariates
    y2 = om.apply({'params': vo}, x, stat * 0 + 3.0, past * 0 - 1.0, fut, train=False)
    # initial scale: first-layer kernel std in official vs fast init (same fan-in scaling)
    so = float(vo['StackedMLPResidual_0']['MLPResidual_0']['Dense_0']['kernel'][:C].std()); sf = float(vf0['enc_hid_ts'].std())
    rows.append(dict(context=C, max_abs_diff_official_vs_fast=diff, max_abs_diff_chunked_forward=diff_chunk, max_abs_diff_chunked_gradient=diff_grad, output_scale=float(jnp.abs(yo).mean()), ablation_invariance_diff=float(jnp.abs(yo - y2).max()),
                     params_official=n_off, params_fast=n_fast, enc_kernel_std_official=so, enc_kernel_std_fast_init=sf))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); os.makedirs(os.path.join(data.ROOT, 'results'), exist_ok=True)
df.to_csv(os.path.join(data.ROOT, 'results', 'tide_equivalence_test.csv'), index=False, float_format='%.6g')
assert (df.max_abs_diff_official_vs_fast < 1e-4).all(), 'TideFast does not reproduce the official Tide'
assert (df.max_abs_diff_chunked_forward < 1e-5).all() and (df.max_abs_diff_chunked_gradient < 1e-5).all(), 'chunking changes the function'
print('PASS: TideFast reproduces the official Tide')
