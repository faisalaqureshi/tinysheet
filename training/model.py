"""Tiny axial network: every cell looks along its row and its column, then every row gets a label."""
import jax, jax.numpy as jnp, numpy as np
from feats import NF, NH, NW, RF
E, D, RW, K = 20, 48, 96, 5
DIL = (1, 2, 4)
NC = 6


def init(seed=0):
    r = np.random.RandomState(seed)
    g = lambda i, o: (r.randn(i, o) * np.sqrt(2. / i)).astype(np.float32)
    P = {'emb': (r.randn(NH, E) * .1).astype(np.float32), 'in_w': g(NF + E + 2, D), 'in_b': np.zeros(D, np.float32)}
    for b in range(len(DIL)):
        P[f'm{b}_w'] = g(5 * D, D) * .5
        P[f'm{b}_b'] = np.zeros(D, np.float32)
        P[f'c{b}'] = (r.randn(K, D) * .2).astype(np.float32)
        P[f'n{b}'] = np.ones(D, np.float32)
    P['r_w'] = g(3 * D + RF, RW)
    P['r_b'] = np.zeros(RW, np.float32)
    for b in range(3):
        P[f'rc{b}'] = (r.randn(K, RW) * .2).astype(np.float32)
        P[f'rm{b}_w'] = g(RW, RW) * .5
        P[f'rm{b}_b'] = np.zeros(RW, np.float32)
        P[f'rn{b}'] = np.ones(RW, np.float32)
    P['lo_w'] = g(RW, NC) * .1
    P['lo_b'] = np.zeros(NC, np.float32)
    P['co_w'] = g(D + RW, NC) * .1
    P['co_b'] = np.zeros(NC, np.float32)
    return {k: jnp.asarray(v) for k, v in P.items()}


def norm(x, s):
    return x * s / jnp.sqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-3)


def dwconv(x, w, d):
    """depthwise over axis 1 (rows), zero padded. x: B,R,...,D"""
    h = K // 2
    out = 0
    R = x.shape[1]
    for k in range(K):
        o = (k - h) * d
        if o == 0:
            s = x
        else:
            pad = jnp.zeros_like(x[:, :min(abs(o), R)])
            s = jnp.concatenate([x[:, o:], pad], 1)[:, :R] if o > 0 else jnp.concatenate([pad, x[:, :o]], 1)[:, :R]
        out = out + s * w[k]
    return out


def apply(P, F, W, RFt, rmask, drop=0., key=None):
    """F: B,R,C,NF  W: B,R,C,NW  RFt: B,R,RF  rmask: B,R (1 = real row)"""
    B, R, C, _ = F.shape
    ne = F[..., :1]
    wm = (W > 0)[..., None].astype(jnp.float32)
    keep = 1.
    if key is not None:
        k1, k2, k3 = jax.random.split(key, 3)
        wm = wm * jax.random.bernoulli(k1, .75, wm.shape)
    e = (P['emb'][W] * wm).sum(-2) / jnp.maximum(1., wm.sum(-2))
    ci = jnp.arange(C, dtype=jnp.float32)
    pos = jnp.stack([(ci == 0).astype(jnp.float32), jnp.log1p(ci) / 3], -1)
    pos = jnp.broadcast_to(pos, (B, R, C, 2)) * rmask[..., None, None]
    x = jax.nn.relu(jnp.concatenate([F, e, pos], -1) @ P['in_w'] + P['in_b'])
    x = x * rmask[..., None, None]
    cn = jnp.maximum(1., ne.sum(1, keepdims=True))
    rn = jnp.maximum(1., ne.sum(2, keepdims=True))
    for b, d in enumerate(DIL):
        rm = (x * ne).sum(2, keepdims=True) / rn
        rx = (x * ne).max(2, keepdims=True)
        cm = (x * ne).sum(1, keepdims=True) / cn
        cv = dwconv(x, P[f'c{b}'], d)
        z = jnp.concatenate([x, jnp.broadcast_to(rm, x.shape), jnp.broadcast_to(rx, x.shape), jnp.broadcast_to(cm, x.shape), cv], -1)
        y = jax.nn.relu(z @ P[f'm{b}_w'] + P[f'm{b}_b'])
        if key is not None and b == 1:
            y = y * jax.random.bernoulli(k2, 1 - drop, y.shape) / (1 - drop)
        x = norm(x + y, P[f'n{b}']) * rmask[..., None, None]
    rm = (x * ne).sum(2) / rn[:, :, 0]
    rx = (x * ne).max(2)
    r = jax.nn.relu(jnp.concatenate([rm, rx, x[:, :, 0], RFt], -1) @ P['r_w'] + P['r_b']) * rmask[..., None]
    for b, d in enumerate((1, 2, 4)):
        y = jax.nn.relu((r + dwconv(r, P[f'rc{b}'], d)) @ P[f'rm{b}_w'] + P[f'rm{b}_b'])
        if key is not None and b == 1:
            y = y * jax.random.bernoulli(k3, 1 - drop, y.shape) / (1 - drop)
        r = norm(r + y, P[f'rn{b}']) * rmask[..., None]
    lo = r @ P['lo_w'] + P['lo_b']
    co = jnp.concatenate([x, jnp.broadcast_to(r[:, :, None], (B, R, C, RW))], -1) @ P['co_w'] + P['co_b']
    return lo, co


def nparams(P):
    return sum(int(np.prod(v.shape)) for v in P.values())
