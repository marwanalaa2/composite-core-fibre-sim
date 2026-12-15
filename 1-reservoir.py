#!/usr/bin/env python3
"""
Delay-line photonic reservoir: memory capacity, NARMA-10, and their dependence on
readout noise colour and converter depth.

Two architectures are implemented because the earlier manuscript does not say which
one produced its numbers, and they do not agree:

  "phase"   one nonlinearity, time-multiplexed.  Every virtual node in a symbol sees
            the same input sample, differing only by its mask weight:
                x_i[k] = sin^2( alpha ( m_i u[k] + gamma x_N[k-1] ) )
            This is the published delay-line architecture (Appeltant 2011).

  "tapped"  each node reads the input at its own delay, so the state holds a window
            of past samples:
                x_i[k] = sin^2( alpha ( m_i u[k-i] + gamma x_N[k-1] ) )

Readout: ridge regression on the node states, standardised on the training block only.
"""
import json
import numpy as np

N = 40
T_TRAIN, T_TEST = 1500, 1500
MAXDELAY = 40
LAM = 1e-8

def make_mask(n, scale=1.0, seed=3):
    return scale * np.random.default_rng(seed).uniform(-1.0, 1.0, n)

def pink(n, rng):
    w = rng.normal(0, 1, n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n)
    spec[1:] /= np.sqrt(f[1:])
    p = np.fft.irfft(spec, n)
    return p / p.std()

def simulate(u, alpha, gamma, mask, arch="phase", noise=0.0, colour="white", bits=None, seed=1):
    r = np.random.default_rng(seed)
    n = len(u)
    if colour == "white":
        nz = r.normal(0, 1, n)
    elif colour == "pink":
        nz = pink(n, r)
    else:
        nz = np.cumsum(r.normal(0, 1, n)); nz = nz / nz.std()
    X = np.zeros((n, len(mask)))
    prev = 0.0
    start = len(mask) if arch == "tapped" else 1
    for k in range(start, n):
        base = mask * (u[k] if arch == "phase" else np.array([u[k - i] for i in range(len(mask))]))
        drive = alpha * (base + gamma * prev + noise * nz[k])
        if bits is not None:
            drive = np.round(drive * (2 ** bits - 1)) / (2 ** bits - 1)
        X[k] = np.sin(drive) ** 2
        prev = X[k, -1]
    return X

def _fit(X, y):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    Z1 = np.hstack([Z, np.ones((len(Z), 1))])
    w = np.linalg.solve(Z1.T @ Z1 + LAM * np.eye(Z1.shape[1]), Z1.T @ y)
    return lambda Q: np.hstack([(Q - mu) / sd, np.ones((len(Q), 1))]) @ w

def memory_capacity(X, u, maxdelay=MAXDELAY):
    tr, te = slice(0, T_TRAIN), slice(T_TRAIN, T_TRAIN + T_TEST)
    cap = 0.0
    for d in range(1, maxdelay + 1):
        y = np.concatenate([np.zeros(d), u[:-d]])
        p = _fit(X[tr], y[tr])(X[te])
        cap += np.corrcoef(p, y[te])[0, 1] ** 2
    return float(cap)

def narma10(X, u):
    n = len(u); y = np.zeros(n)
    for k in range(11, n):
        y[k] = 0.3 * y[k-1] + 0.05 * y[k-1] * y[k-10:k].sum() + 1.5 * u[k-10] * u[k] + 0.1
    tr, te = slice(0, T_TRAIN), slice(T_TRAIN, T_TRAIN + T_TEST)
    p = _fit(X[tr], y[tr])(X[te])
    return float(np.mean((p - y[te]) ** 2) / np.var(y[te]))

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    u = rng.uniform(0, 0.5, T_TRAIN + T_TEST)
    mask = make_mask(N, 1.0)
    out = {"config": dict(N=N, T_train=T_TRAIN, T_test=T_TEST, maxdelay=MAXDELAY),
           "architectures": {}, "noise": [], "adc": []}
    for arch in ("phase", "tapped"):
        X = simulate(u, 0.7, 0.5, mask, arch=arch)
        out["architectures"][arch] = dict(mc=memory_capacity(X, u), narma=narma10(X, u))
    base = simulate(u, 0.7, 0.5, mask, arch="tapped")
    for colour in ("white", "pink", "drift"):
        for ns in (0.0, 0.002, 0.01, 0.03):
            X = simulate(u, 0.7, 0.5, mask, arch="tapped", noise=ns, colour=colour)
            out["noise"].append(dict(colour=colour, sigma=ns,
                                     mc=memory_capacity(X, u), narma=narma10(X, u)))
    for bits in (4, 5, 6, 7, 8, None):
        X = simulate(u, 0.7, 0.5, mask, arch="tapped", noise=0.002, bits=bits)
        out["adc"].append(dict(bits=bits, mc=memory_capacity(X, u), narma=narma10(X, u)))
    print(json.dumps(out, indent=1))
    json.dump(out, open("reservoir_results.json", "w"), indent=1)
