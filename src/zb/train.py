"""Training / evaluation of ZAPBench trace forecasters (JAX).

Models are the official zapbench `Nlinear` (the paper's "Linear") and `Tsmixer` classes.
The training loop re-implements the official protocol without clu/grain/orbax:
  * AdamW, lr 1e-3 constant, weight decay 1e-4, batch size 8, MAE (L1) loss
  * training windows: stride 1, all 8 training conditions pooled, reshuffled each epoch
  * validation every 250 steps on all validation windows (batch 8, remainder dropped)
  * early stopping on val loss (min_delta 1e-4, patience 20 validations; official semantics)
  * inference with the best-validation-loss checkpoint
"""
import dataclasses, json, math, os, pickle, queue, threading, time
from typing import Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from zb import constants, data
from zb.evalutil import BATCH, H, cov_batch, evaluate, get_data, n_past  # noqa: F401
from zb.models import nlinear, tsmixer, tide_fast

VAL_EVERY = 250
LR, WD = 1e-3, 1e-4
ES_MIN_DELTA, ES_PATIENCE = 1e-4, 20


# ----------------------------------------------------------------------------- models
class LinearFast(nn.Module):
    """Numerically identical re-implementation of official `Nlinear` (normalization=False,
    constant_init=True): one Dense(T -> 32) shared by all neurons, applied along time.
    Uses a single einsum (avoids two 70 MB transposes). Measured on this 6-core CPU: ~2x faster at context 4
    (0.115 s vs 0.231 s per training step) but only ~1% faster at context 256 (0.814 s vs 0.825 s).
    Parameter tree matches the official module ('Dense_0': kernel (T, 32), bias (32,)).
    """

    @nn.compact
    def __call__(self, x, train=False):
        t = x.shape[1]
        kernel = self.param('kernel', lambda key, shape: jnp.full(shape, 1.0 / t, jnp.float32), (t, H))
        bias = self.param('bias', nn.initializers.zeros, (H,))
        return jnp.einsum('btf,th->bhf', x, kernel) + bias[None, :, None]


def base_module(kind: str, ctx: int, name=None) -> nn.Module:
    """Official hyper-parameters from zapbench/ts_forecasting/configs/{linear,tsmixer}.py."""
    if kind == 'linear':
        return LinearFast(name=name)
    if kind == 'tide':   # official config with past and static covariates ablated (see models/tide_fast.py)
        return tide_fast.TideFast(ctx=ctx, name=name)
    if kind == 'linear_official':
        return nlinear.Nlinear(nlinear.NlinearConfig(
            num_outputs=H, constant_init=True, normalization=False))
    if kind == 'tsmixer':
        short = ctx <= 4
        return tsmixer.Tsmixer(tsmixer.TsmixerConfig(
            activation='relu', dropout=0.0, instance_norm=not short,
            feature_mix_residual=True, mlp_dim=256 if short else 128, n_block=2, norm='',
            revert_instance_norm=True, time_mix_mlp_dim=-1, time_mix_only=False,
            time_mix_residual=True, block_residual=False, pred_len=H), name=name)
    raise ValueError(kind)


class RegionModel(nn.Module):
    """Region-specific model: one independent copy of the base model per spatial parcel.

    Each copy sees only its parcel's neurons (feature mixing, if any, stays inside a parcel).
    Parcels are trained jointly under the benchmark's overall MAE loss and a single validation/early-stopping
    signal; parameters are not shared across parcels, so gradients are independent.
    """
    kind: str = 'linear'
    ctx: int = 4
    groups: tuple = ()

    @nn.compact
    def __call__(self, x, s=None, z_int=None, z_static=None, train=False):
        outs = []
        order = np.concatenate([np.asarray(g) for g in self.groups])
        for r, g in enumerate(self.groups):
            outs.append(base_module(self.kind, self.ctx, name=f'region{r}')(x[:, :, np.asarray(g)], train=train))
        y = jnp.concatenate(outs, axis=2)
        return y[:, :, np.argsort(order)]


STIM_SCALE = 0.01     # output scale of the stimulus term (inputs are O(1) and numerous; unscaled, lr 1e-3 is unstable)
STATIC_SCALE = 0.05   # output scale of the static-descriptor offset


class CovHead(nn.Module):
    """Cheap covariate additions on top of an official model (added to its forecast).

    stim:        scheduled+past stimulus features s (B, L, K) -> forecast offset.
                 If interact_dim == 0 the offset is shared by all neurons.
                 Otherwise it is a rank-R bilinear form  sum_r A_r(s)[h] * V_r(z_int[n]),
                 i.e. neurons respond to the stimulus according to their static descriptors.
    static_dim:  additive per-horizon offset linear in static neuron descriptors z_static.
    """
    stim: bool = False
    interact_dim: int = 0
    static_dim: int = 0
    rank: int = 8

    @nn.compact
    def __call__(self, s, z_int, z_static):
        out = 0.0
        if self.stim:
            b = s.shape[0]
            if self.interact_dim > 0:
                a = nn.Dense(H * self.rank, kernel_init=nn.initializers.zeros)(s.reshape(b, -1))
                a = a.reshape(b, H, self.rank)
                v = nn.Dense(self.rank, kernel_init=nn.initializers.normal(0.1))(z_int)  # (F, r)
                out = out + STIM_SCALE * jnp.einsum('bhr,fr->bhf', a, v)
            else:
                a = nn.Dense(H, kernel_init=nn.initializers.zeros)(s.reshape(b, -1))
                out = out + STIM_SCALE * a[:, :, None]
        if self.static_dim > 0:
            u = nn.Dense(H, kernel_init=nn.initializers.zeros)(z_static)  # (F, H)
            out = out + STATIC_SCALE * u.T[None]
        return out


class Model(nn.Module):
    base: nn.Module
    head: Optional[nn.Module] = None
    base_cov: bool = False   # True for models that consume the stimulus covariates themselves (TiDE)

    @nn.compact
    def __call__(self, x, s=None, z_int=None, z_static=None, train=False):
        y = self.base(x, s, train=train) if self.base_cov else self.base(x, train=train)
        if self.head is not None:
            y = y + self.head(s, z_int, z_static)
        return y


@dataclasses.dataclass
class RunSpec:
    name: str
    kind: str                       # 'linear' | 'tsmixer' | 'tide'
    ctx: int                        # 4 or 256
    seed: int
    stim: bool = False
    interact: Sequence[str] = ()    # static groups multiplying the stimulus term: 'pos','stats'
    static: Sequence[str] = ()      # static groups entering additively: 'pos','stats'
    region_model: bool = False      # True = independent model per spatial parcel (see RegionModel)
    max_steps: int = 40000

    @property
    def uses_cov(self):
        return self.stim or len(self.static) > 0 or self.kind == 'tide'


# ----------------------------------------------------------------------------- inputs
class Inputs:
    """Holds the arrays shared by all runs (memory-mapped traces, covariates, static features)."""

    def __init__(self, load_covariates=True):
        self.X = data.load_traces()
        self.S = None
        self.static = {}
        self.region_of = None
        if load_covariates:
            self.S = np.load(os.path.join(data.RAW, 'stimuli_features.npy')).astype(np.float32)  # raw, in [-1, 1]
            d = os.path.join(data.RAW, 'derived')
            self.static['pos'] = np.load(os.path.join(d, 'z_pos.npy'))
            self.static['stats'] = np.load(os.path.join(d, 'z_stats.npy'))
            rp = os.path.join(d, 'region_id.npy')
            if os.path.exists(rp):
                self.region_of = np.load(rp)

    def z(self, groups, cols=None):
        if not groups:
            return np.zeros((self.X.shape[1] if cols is None else len(cols), 1), np.float32)
        z = np.concatenate([self.static[g] for g in groups], axis=1)
        return z if cols is None else z[cols]


def make_model(spec: RunSpec, inp: Inputs, cols=None):
    if spec.region_model:
        groups = tuple(tuple(int(i) for i in np.where(inp.region_of == r)[0]) for r in range(int(inp.region_of.max()) + 1))
        return RegionModel(kind=spec.kind, ctx=spec.ctx, groups=groups), None, None
    base = base_module(spec.kind, spec.ctx)
    if spec.kind == 'tide':
        return Model(base=base, base_cov=True), None, None
    if not spec.uses_cov:
        return Model(base=base), None, None
    zi = inp.z(spec.interact, cols)
    zs = inp.z(spec.static, cols)
    head = CovHead(stim=spec.stim, interact_dim=zi.shape[1] if (spec.stim and spec.interact) else 0,
                   static_dim=zs.shape[1] if spec.static else 0)
    return Model(base=base, head=head), zi, zs


# ----------------------------------------------------------------------------- training
def _prefetch(gen, size=3):
    q = queue.Queue(size)
    def work():
        try:
            for item in gen:
                q.put(item)
            q.put(None)
        except Exception as e:  # propagate to consumer
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        if isinstance(item, Exception):
            raise item
        yield item


def train(spec: RunSpec, inp: Inputs, out_dir: str, log=print, ckpt_every=1000, cols=None):
    os.makedirs(out_dir, exist_ok=True)   # cols: neuron subset for smoke tests only; None = all neurons
    F = inp.X.shape[1] if cols is None else len(cols)
    model, zi, zs = make_model(spec, inp, cols)
    zi_j = None if zi is None else jnp.asarray(zi)
    zs_j = None if zs is None else jnp.asarray(zs)

    tr_starts, _ = data.windows(constants.CONDITIONS_TRAIN, 'train', spec.ctx)
    va_starts, _ = data.windows(constants.CONDITIONS_TRAIN, 'val', spec.ctx)
    n_tr = len(tr_starts)
    n_va_batches = len(va_starts) // BATCH
    log(f'[{spec.name}] F={F} train windows={n_tr} val windows={len(va_starts)} '
        f'(batches {n_va_batches}) steps/epoch={n_tr // BATCH}')

    key = jax.random.PRNGKey(spec.seed)
    ncov = 0 if inp.S is None else inp.S.shape[1]
    x0 = jnp.ones((1, spec.ctx, F))
    s0 = jnp.ones((1, n_past(spec.ctx) + H, ncov)) if spec.uses_cov else None
    params = model.init(key, x0, s0, zi_j, zs_j, train=False)['params']
    nparam = sum(p.size for p in jax.tree_util.tree_leaves(params))
    opt = optax.adamw(LR, weight_decay=WD, eps=1e-8)
    opt_state = opt.init(params)

    def loss_fn(p, x, y, s):
        pred = model.apply({'params': p}, x, s, zi_j, zs_j, train=False)
        return jnp.mean(jnp.abs(pred - y))

    @jax.jit
    def train_step(p, o, x, y, s):
        l, g = jax.value_and_grad(loss_fn)(p, x, y, s)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l

    @jax.jit
    def val_step(p, x, y, s):
        return loss_fn(p, x, y, s)

    # ---- resume
    state_path = os.path.join(out_dir, 'state.pkl')
    best_path = os.path.join(out_dir, 'best_params.msgpack')
    st = dict(step=0, es_best=math.inf, es_best_step=0, es_count=0, es_stop=False,
              tb_best=math.inf, tb_step=0, hist=[])
    if os.path.exists(state_path):
        with open(state_path, 'rb') as f:
            blob = pickle.load(f)
        params = serialization.from_bytes(params, blob['params'])
        opt_state = serialization.from_bytes(opt_state, blob['opt'])
        st = blob['st']
        log(f'[{spec.name}] resumed at step {st["step"]}')
    elif os.path.exists(os.path.join(out_dir, 'done.json')):
        return json.load(open(os.path.join(out_dir, 'done.json')))

    def batch_stream(start_step):
        step = start_step
        spe = n_tr // BATCH
        while True:
            ep, i = divmod(step, spe)
            perm = np.random.default_rng([spec.seed, ep]).permutation(n_tr)
            idx = perm[i * BATCH:(i + 1) * BATCH]
            x, y, s = get_data(inp, tr_starts[idx], spec.ctx, cols, spec.uses_cov)
            yield x, y, s
            step += 1

    def validate(p):
        tot = 0.0
        for b in range(n_va_batches):
            x, y, s = get_data(inp, va_starts[b * BATCH:(b + 1) * BATCH], spec.ctx, cols, spec.uses_cov)
            tot += float(val_step(p, x, y, s))
        return tot / n_va_batches

    t0 = time.time(); run_loss = []; t_last = time.time()
    stream = _prefetch(batch_stream(st['step']))
    while True:
        st['step'] += 1
        step = st['step']
        x, y, s = next(stream)
        params, opt_state, l = train_step(params, opt_state, x, y, s)
        run_loss.append(float(l))
        last = False
        if st['es_stop']:
            last = True
        if step >= spec.max_steps:
            last = True
            log(f'[{spec.name}] reached max_steps={spec.max_steps} (safety cap, not an official criterion)')
        if step % VAL_EVERY == 0 or last:
            vl = validate(params)
            # official EarlyStoppingWithStep.update semantics
            if math.isinf(st['es_best']) or st['es_best'] - vl > ES_MIN_DELTA:
                st.update(es_best=vl, es_best_step=step, es_count=0)
            else:
                st['es_stop'] = st['es_count'] >= ES_PATIENCE or st['es_stop']
                st['es_count'] += 1
            if vl < st['tb_best']:  # best-val-loss checkpoint (used for inference)
                st.update(tb_best=vl, tb_step=step)
                with open(best_path, 'wb') as f:
                    f.write(serialization.to_bytes(params))
            st['hist'].append((step, float(np.mean(run_loss[-VAL_EVERY:])), vl))
            now = time.time()
            log(f'[{spec.name}] step {step} train_mae {np.mean(run_loss[-VAL_EVERY:]):.5f} val_mae {vl:.5f} '
                f'best {st["tb_best"]:.5f}@{st["tb_step"]} es_count {st["es_count"]} '
                f'({(now - t_last) / VAL_EVERY:.2f}s/step, {(now - t0) / 60:.1f} min)')
            t_last = now
        if last:
            break
        if step % ckpt_every == 0:
            tmp = state_path + '.tmp'
            with open(tmp, 'wb') as f:
                pickle.dump(dict(params=serialization.to_bytes(params),
                                 opt=serialization.to_bytes(opt_state), st=st), f)
            os.replace(tmp, state_path)
    res = dict(name=spec.name, steps=st['step'], best_step=st['tb_step'], best_val=st['tb_best'],
               es_best_step=st['es_best_step'], n_params=int(nparam), minutes=(time.time() - t0) / 60,
               hist=st['hist'], spec=dataclasses.asdict(spec))
    json.dump(res, open(os.path.join(out_dir, 'done.json'), 'w'))
    if os.path.exists(state_path):
        os.remove(state_path)
    return res


def load_predictor(spec: RunSpec, inp: Inputs, out_dir: str):
    cols = None
    F = inp.X.shape[1]
    model, zi, zs = make_model(spec, inp, cols)
    zi_j = None if zi is None else jnp.asarray(zi)
    zs_j = None if zs is None else jnp.asarray(zs)
    ncov = 0 if inp.S is None else inp.S.shape[1]
    x0 = jnp.ones((1, spec.ctx, F))
    s0 = jnp.ones((1, n_past(spec.ctx) + H, ncov)) if spec.uses_cov else None
    tmpl = model.init(jax.random.PRNGKey(0), x0, s0, zi_j, zs_j, train=False)['params']
    params = serialization.from_bytes(tmpl, open(os.path.join(out_dir, 'best_params.msgpack'), 'rb').read())

    @jax.jit
    def fwd(x, s):
        return model.apply({'params': params}, x, s, zi_j, zs_j, train=False)

    def predict(x, s, starts):
        b = x.shape[0]
        if b < BATCH:  # pad to a fixed batch size to avoid recompilation
            x = np.concatenate([x, np.repeat(x[-1:], BATCH - b, 0)])
            if s is not None:
                s = np.concatenate([s, np.repeat(s[-1:], BATCH - b, 0)])
        return np.asarray(fwd(x, s))[:b]
    return predict, cols
