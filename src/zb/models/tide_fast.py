"""Memory-efficient TiDE for the ZAPBench configuration (official zapbench/ts_forecasting/configs/tide.py).

The official `Tide` (copied verbatim in tide.py, only the two `connectomics` imports are replaced by local shims) tiles
the 26 stimulus covariates over all F = 71,721 neurons, projects them neuron by neuron, and concatenates all-zero blocks
for the ablated past covariates (32 x C values) and static covariates (192 values) to every neuron's input. With the
official setting (past and static covariates ablated, future covariates on) those blocks are exactly zero, and the
covariate projection is identical for every neuron of a window. `TideFast` computes the same function without the zero
blocks and with the per-window projection evaluated once and broadcast; initializer scales follow the official layer
widths (fan-in of the full concatenated input). Equivalence to the official module is checked numerically in
src/14_tide_equivalence_test.py (max absolute difference ~1e-6 with copied weights; the temporal decoder is evaluated in neuron
chunks with gradient checkpointing, which changes memory use but not the function, also tested).
Defaults: hidden 128, one encoder block and one decoder block as in `encoder_decoder_num_hiddens=(128, 128)`, decoder_dim 32,
future-covariate width 32 (hidden 128), temporal decoder hidden 128, ReLU, no dropout, no normalization, residual connections.
"""
import flax.linen as nn
import jax
import jax.numpy as jnp

A_STATIC = 192   # width of the (ablated) static position embedding; only used for the initializer scale


def _lecun_rows(full_in, start, stop):
    def init(key, shape, dtype=jnp.float32):
        return nn.initializers.lecun_normal()(key, (full_in, shape[1]), dtype)[start:stop]
    return init


class TideFast(nn.Module):
    ctx: int = 4
    pred_len: int = 32
    hidden: int = 128
    cov_dim: int = 32
    cov_hidden: int = 128
    decoder_dim: int = 32
    tdec_hidden: int = 128
    chunk: int = 8192   # neurons per chunk in the temporal decoder (peak-memory control; the result does not depend on it)

    @nn.compact
    def __call__(self, x, s=None, train=False):
        """x: B x C x F traces; s: B x (n_past + H) x K stimulus features (only the last H steps are future covariates)."""
        B, C, F = x.shape
        H, cd = self.pred_len, self.cov_dim
        fc = s[:, -H:, :]
        # projected future covariates (one MLPResidual, identical for every neuron of a window)
        fp = nn.Dense(cd, name='fut_out')(nn.relu(nn.Dense(self.cov_hidden, name='fut_hidden')(fc))) + nn.Dense(cd, name='fut_res')(fc)   # B,H,cd
        fpf = fp.reshape(B, H * cd)
        ts = x.transpose((0, 2, 1))   # B,F,C
        full_in = C + A_STATIC + cd * C + H * cd
        fp0 = full_in - H * cd

        def split_dense(name):
            wt = self.param(name + '_ts', _lecun_rows(full_in, 0, C), (C, self.hidden))
            wf = self.param(name + '_fp', _lecun_rows(full_in, fp0, full_in), (H * cd, self.hidden))
            b = self.param(name + '_bias', nn.initializers.zeros, (self.hidden,))
            return jnp.einsum('bfc,ck->bfk', ts, wt) + (fpf @ wf)[:, None, :] + b

        # encoder MLPResidual: input [past ts | zeros | zeros | projected future covariates]
        e = nn.Dense(self.hidden, name='enc_out')(nn.relu(split_dense('enc_hid'))) + split_dense('enc_res')   # B,F,hidden
        # decoder MLPResidual: hidden -> pred_len * decoder_dim
        d = nn.Dense(H * self.decoder_dim, name='dec_out')(nn.relu(nn.Dense(self.hidden, name='dec_hid')(e))) + nn.Dense(H * self.decoder_dim, name='dec_res')(e)
        d = d.reshape(B, F, H, self.decoder_dim)
        # temporal decoder MLPResidual on [decoder output | projected future covariates] -> 1, evaluated in neuron chunks with
        # gradient checkpointing so that the (B, F, H, hidden) activations are never stored for all neurons at once
        D, P, th = self.decoder_dim, cd, self.tdec_hidden
        wd = self.param('tdec_hid', nn.initializers.lecun_normal(), (D + P, th)); bh = self.param('tdec_hid_bias', nn.initializers.zeros, (th,))
        w2 = self.param('tdec_out', nn.initializers.lecun_normal(), (th, 1)); b2 = self.param('tdec_out_bias', nn.initializers.zeros, (1,))
        wr = self.param('tdec_res', nn.initializers.lecun_normal(), (D + P, 1)); br = self.param('tdec_res_bias', nn.initializers.zeros, (1,))
        fp_h = jnp.einsum('bhp,pk->bhk', fp, wd[D:])[:, None] + bh      # B,1,H,th   (per window)
        fp_r = jnp.einsum('bhp,po->bho', fp, wr[D:])[:, None] + br      # B,1,H,1

        @jax.checkpoint
        def tdec(dc):   # dc: B,Fc,H,D -> B,Fc,H
            h = nn.relu(jnp.einsum('bfhd,dk->bfhk', dc, wd[:D]) + fp_h)
            return (jnp.einsum('bfhk,ko->bfho', h, w2) + b2 + jnp.einsum('bfhd,do->bfho', dc, wr[:D]) + fp_r)[..., 0]

        if F <= self.chunk:
            y = tdec(d)
        else:
            n = -(-F // self.chunk); pad = n * self.chunk - F
            dp = jnp.pad(d, ((0, 0), (0, pad), (0, 0), (0, 0))).reshape(B, n, self.chunk, H, D).transpose(1, 0, 2, 3, 4)
            y = jax.lax.map(tdec, dp).transpose(1, 0, 2, 3).reshape(B, n * self.chunk, H)[:, :F]   # B,F,H
        y = y + nn.Dense(H, name='lin_res')(ts)
        return y.transpose((0, 2, 1))   # B,H,F
