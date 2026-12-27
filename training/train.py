"""Train and score. usage: train.py <fold|all> <steps> <out>
fold k: train on the other 9 folds of SAUS+CIUS+DeEx plus made sheets, test on fold k.
all: train on all three, for the shipped model and the never-seen Troy test."""
import sys, pickle, time, os
import numpy as np, jax, jax.numpy as jnp, optax
from common import load, CL
from feats import featurize, rowfeats
import model as M
TR, TC = 72, 20      # training crop
WR, WC, ST = 96, 32, 48  # inference window


def prep(d):
    F, W = featurize(d['grid'], 256)
    R, C = F.shape[:2]
    L = np.full(R, -1, np.int8)
    Y = np.full((R, C), -1, np.int8)
    for i, l in enumerate(d['line']):
        if l:
            L[i] = CL.index(l)
        for j, c in enumerate(d['cell'][i][:C]):
            if c:
                Y[i, j] = CL.index(c)
    L[~(F[..., 0] > 0).any(1)] = -1
    Y[F[..., 0] == 0] = -1
    return dict(name=d['name'], src=d['src'], fold=d.get('fold', -1), F=F, W=W, RF=rowfeats(F), L=L, Y=Y)


def dataset():
    if os.path.exists('prep.pkl'):
        return pickle.load(open('prep.pkl', 'rb'))
    t = time.time()
    D = [prep(d) for n in ('saus', 'cius', 'deex', 'troy') for d in load(n)] + [prep(d) for d in pickle.load(open('syn.pkl', 'rb'))]
    pickle.dump(D, open('prep.pkl', 'wb'))
    print('prepared', len(D), 'in %.0fs' % (time.time() - t), flush=True)
    return D


def crop(d, r):
    F, W, RFt, L, Y = d['F'], d['W'], d['RF'], d['L'], d['Y']
    R, C = L.shape[0], F.shape[1]
    u = r.rand()
    if R <= TR:
        rows = np.arange(R)
    else:
        s = 0 if u < .4 else R - TR if u < .6 else r.randint(0, R - TR + 1)
        rows = np.arange(s, s + TR)
    if r.rand() < .3 and len(rows) > 8:  # drop some data rows
        dm = (L[rows] == 3) & (r.rand(len(rows)) < r.rand() * .6)
        rows = rows[~dm]
    cols = np.arange(C)
    if C > TC:
        cols = np.concatenate([[0], np.sort(r.choice(np.arange(1, C), TC - 1, False))]) if r.rand() < .7 else np.arange(TC)
    elif C > 3 and r.rand() < .3:
        k = r.randint(max(2, C // 2), C + 1)
        cols = np.concatenate([[0], np.sort(r.choice(np.arange(1, C), k - 1, False))])
    o = [np.zeros((TR, TC, F.shape[2]), np.float32), np.zeros((TR, TC, W.shape[2]), np.int32), np.zeros((TR, RFt.shape[1]), np.float32), np.zeros(TR, np.float32), np.full(TR, -1, np.int32), np.full((TR, TC), -1, np.int32)]
    n, m = len(rows), len(cols)
    ix = np.ix_(rows, cols)
    o[0][:n, :m] = F[ix]
    o[1][:n, :m] = W[ix]
    o[2][:n] = RFt[rows]
    o[3][:n] = 1
    o[4][:n] = np.where((o[0][:n, :, 0] > 0).any(1), L[rows], -1)
    o[5][:n, :m] = Y[ix]
    if r.rand() < .25:  # hide exact position cues now and then
        o[2][:, 1:4] *= 0
    return o


WL = jnp.array([1.3, 2., 1.8, .6, 1.8, 1.3])


@jax.jit
def infer(P, F, W, RFt, m):
    lo, co = M.apply(P, F, W, RFt, m)
    return jax.nn.log_softmax(lo), jax.nn.log_softmax(co)


def predict(P, d):
    """Overlapping windows; each row takes the window where it is most central. Extra columns go in blocks beside column 0."""
    F, W, RFt = d['F'], d['W'], d['RF']
    R, C = F.shape[:2]
    lo = np.zeros((R, 6), np.float32)
    co = np.zeros((R, C, 6), np.float32)
    blocks = [np.arange(min(C, WC))] + [np.concatenate([[0], np.arange(s, min(C, s + WC - 1))]) for s in range(WC, C, WC - 1)]
    starts = [0] if R <= WR else list(range(0, R - WR, ST)) + [R - WR]
    job = []
    for s in starts:
        a = s if s == 0 else s + (WR - ST) // 2
        for bi, c in enumerate(blocks):
            job.append((s, a, bi, c))
    B = 8
    for q in range(0, len(job), B):
        js = job[q:q + B]
        n = 1 if len(job) == 1 else B
        f = np.zeros((n, WR, WC, F.shape[2]), np.float32)
        w = np.zeros((n, WR, WC, W.shape[2]), np.int32)
        rf = np.zeros((n, WR, RFt.shape[1]), np.float32)
        m = np.zeros((n, WR), np.float32)
        for k, (s, a, bi, c) in enumerate(js):
            e = min(R, s + WR)
            f[k, :e - s, :len(c)] = F[s:e][:, c]
            w[k, :e - s, :len(c)] = W[s:e][:, c]
            rf[k, :e - s] = RFt[s:e]
            m[k, :e - s] = 1
        l, y = map(np.asarray, infer(P, f, w, rf, m))
        for k, (s, a, bi, c) in enumerate(js):
            e = min(R, s + WR)
            if bi == 0:
                lo[a:e] = l[k, a - s:e - s]
            use = slice(0, len(c)) if bi == 0 else slice(1, len(c))
            co[a:e, c[use]] = y[k, a - s:e - s, use]
    return lo, co


def quant(P):
    """8-bit weights, one scale per output channel"""
    Q = {}
    for k, v in P.items():
        v = np.asarray(v)
        s = np.maximum(np.abs(v).max(0, keepdims=True) if v.ndim > 1 else np.abs(v).max(keepdims=True), 1e-8) / 127
        Q[k] = jnp.asarray((np.round(v / s) * s).astype(np.float32)) if v.ndim > 1 else jnp.asarray(v.astype(np.float16).astype(np.float32))
    return Q


def fit(train, steps, seed=0, B=16, log=True):
    r = np.random.RandomState(seed)
    by = {}
    for d in train:
        if (d['L'] >= 0).any():
            by.setdefault(d['src'], []).append(d)
    names = sorted(by)
    base = {'saus': .22, 'cius': .16, 'deex': .37, 'syn': .25, 'troy': .2}
    p = np.array([base[n] for n in names])
    p /= p.sum()
    P = M.init(seed)
    sch = optax.warmup_cosine_decay_schedule(0, 4e-3, min(200, steps // 10), steps, 5e-5)
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(sch, weight_decay=.02))
    st = opt.init(P)

    def loss(P, b, key):
        F, W, RFt, m, L, Y = b
        lo, co = M.apply(P, F, W, RFt, m, .15, key)

        def ce(z, y):
            ok = (y >= 0)
            y = jnp.maximum(y, 0)
            w = WL[y] * ok
            l = -jnp.take_along_axis(jax.nn.log_softmax(z), y[..., None], -1)[..., 0]
            return l * w, w
        a, aw = ce(lo, L)
        c, cw = ce(co, Y)
        # rows within a sheet are near-duplicates, so average half per sheet, half overall
        pf = lambda l, w, ax: .5 * l.sum() / jnp.maximum(1, w.sum()) + .5 * (l.sum(ax) / jnp.maximum(1, w.sum(ax))).mean()
        return pf(a, aw, 1) + .6 * pf(c, cw, (1, 2))

    @jax.jit
    def step(P, st, A, b, key, dec):
        l, g = jax.value_and_grad(loss)(P, b, key)
        u, st = opt.update(g, st, P)
        P = optax.apply_updates(P, u)
        return P, st, jax.tree.map(lambda a, p: a * dec + p * (1 - dec), A, P), l
    A = P
    key = jax.random.PRNGKey(seed)
    t = time.time()
    run = []
    for i in range(steps):
        ds = [by[names[k]][r.randint(len(by[names[k]]))] for k in r.choice(len(names), B, p=p)]
        b = [np.stack(x) for x in zip(*[crop(d, r) for d in ds])]
        key, k = jax.random.split(key)
        P, st, A, l = step(P, st, A, b, k, min(.998, (1 + i) / (10 + i)))
        run.append(l)
        if log and (i + 1) % 300 == 0:
            print(f'step {i+1} loss {np.mean([float(x) for x in run]):.4f} {time.time()-t:.0f}s', flush=True)
            run = []
    return A


def score(P, ds):
    from common import prf
    line, cell, hdr = [], [], []
    for d in ds:
        lo, co = predict(P, d)
        pl, pc = lo.argmax(-1), co.argmax(-1)
        k = d['L'] >= 0
        line += zip(d['L'][k].tolist(), pl[k].tolist())
        k2 = d['Y'] >= 0
        cell += zip(d['Y'][k2].tolist(), pc[k2].tolist())
        hdr.append(bool(((d['L'] == 1) == (pl == 1))[k].all()))
    nm = lambda z: [(CL[a], CL[b]) for a, b in z]
    return prf(nm(line)), prf(nm(cell)), float(np.mean(hdr)), line, cell, hdr


def show(tag, s):
    for w, (f, a, m) in (('rows ', s[0]), ('cells', s[1])):
        print(f'{tag:14s} {w}', ' '.join(f'{k[:6]} {v:.3f}' for k, v in f.items()), f'| acc {a:.3f} macro {m:.3f}', flush=True)
    print(f'{tag:14s} header rows exactly right in {s[2]:.1%} of files', flush=True)


if __name__ == '__main__':
    fold, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    D = dataset()
    real3 = [d for d in D if d['src'] in ('saus', 'cius', 'deex')]
    syn = [d for d in D if d['src'] == 'syn']
    if fold == 'all':
        P = fit(real3 + syn, steps)
        test = []
    else:
        k = int(fold)
        P = fit([d for d in real3 if d['fold'] != k] + syn, steps)
        test = [d for d in real3 if d['fold'] == k]
    print('params', M.nparams(P))
    Q = quant(P)
    pickle.dump({k: np.asarray(v) for k, v in P.items()}, open(out + '.pkl', 'wb'))
    if test:
        res = {}
        for s in ('saus', 'cius', 'deex'):
            res[s] = score(Q, [d for d in test if d['src'] == s])
            show(s, res[s])
        pickle.dump({s: r[3:] for s, r in res.items()}, open(out + '_res.pkl', 'wb'))
