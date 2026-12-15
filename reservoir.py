#!/usr/bin/env python3
"""
Delay-loop photonic reservoir: memory capacity, NARMA-10, the dependence on readout
noise colour and converter depth, and why the operating point matters more than either.

Node update (the paper's equation 1):
    x_i(k) = sin( beta x_{i-1}(k-1) + gamma m_i u(k) + phi_0 )
N = 50 nodes, mask uniform on [-1, 1], features standardised on the training block,
ridge 1e-3, 3000 samples to train and 3000 to test, u uniform on [0, 0.5].

Two input conventions are reported because the earlier text never said which one
produced its numbers:
    "phase"  every node in a symbol sees the same sample  (equation 1, this paper)
    "tap"    each node reads the input at its own delay
"""
import json
import numpy as np

N, GAMMA, PHI0 = 50, 0.10, 1.30
BETA = 1.25                  # operating point adopted in this paper
LAM = 1e-3
T_TRAIN, T_TEST = 3000, 3000
MAXDELAY = 40
UMAX = 0.5
SETTLE = 200

def make_mask(n, seed=3):
    return np.random.default_rng(seed).uniform(-1.0, 1.0, n)

def pink(n, rng):
    w = rng.normal(0, 1, n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n)
    spec[1:] /= np.sqrt(f[1:])
    p = np.fft.irfft(spec, n)
    return p / p.std()

def simulate(u, mask, beta=BETA, noise=0.0, colour="white", arch="phase", seed=1):
    r = np.random.default_rng(seed)
    n = len(u)
    if colour == "white":
        nz = r.normal(0, 1, n)
    elif colour == "pink":
        nz = pink(n, r)
    else:
        nz = np.cumsum(r.normal(0, 1, n)); nz = nz / nz.std()
    X = np.zeros((n, len(mask)))
    prev = np.zeros(len(mask))
    start = len(mask) if arch == "tap" else 1
    for k in range(start, n):
        base = (np.array([u[k - i] for i in range(len(mask))]) if arch == "tap" else u[k]) * mask
        x = np.sin(beta * np.roll(prev, 1) + GAMMA * base + PHI0 + noise * nz[k])
        X[k] = x
        prev = x
    return X[SETTLE:]

def quantise(X, bits, mode="agc", train=slice(0, T_TRAIN)):
    """Uniform quantiser.  mode 'agc' takes each node's own range from the training
    block (what a per-node automatic gain control does); 'fixed' takes one range for
    all nodes over the whole record."""
    if mode == "agc":
        lo = np.percentile(X[train], 0.1, axis=0)
        hi = np.percentile(X[train], 99.9, axis=0)
    else:
        lo, hi = X.min(), X.max()
    step = (hi - lo) / (2 ** bits - 1)
    return np.round((X - lo) / step) * step + lo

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

def main():
    rng = np.random.default_rng(7)
    u_full = rng.uniform(0, UMAX, T_TRAIN + T_TEST + SETTLE)
    u = u_full[SETTLE:]
    mask = make_mask(N)
    out = {"config": dict(N=N, beta=BETA, gamma=GAMMA, phi0=PHI0, ridge=LAM,
                          T_train=T_TRAIN, T_test=T_TEST, maxdelay=MAXDELAY,
                          u_max=UMAX, settle=SETTLE),
           "beta_sweep": [], "architectures": {}, "noise": [], "adc": [], "seeds": []}

    for beta in (0.5, 0.75, 0.95, 1.25, 1.50, 1.75, 2.0, 2.5):
        X = simulate(u_full, mask, beta=beta)
        row = dict(beta=beta, state_sd=float(X.std()), mc=memory_capacity(X, u),
                   narma=narma10(X, u), narma_6bit=narma10(quantise(X, 6), u))
        out["beta_sweep"].append(row)
        print("beta %.2f: sd %.3f  MC %6.2f  NARMA %.3f  6-bit %.3f" %
              (beta, row["state_sd"], row["mc"], row["narma"], row["narma_6bit"]))

    for arch in ("phase", "tap"):
        X = simulate(u_full, mask, arch=arch)
        out["architectures"][arch] = dict(mc=memory_capacity(X, u), narma=narma10(X, u),
                                          state_sd=float(X.std()))

    for colour in ("white", "pink", "drift"):
        for ns in (0.0, 0.002, 0.01, 0.03):
            X = simulate(u_full, mask, noise=ns, colour=colour)
            out["noise"].append(dict(colour=colour, sigma=ns,
                                     mc=memory_capacity(X, u), narma=narma10(X, u)))

    X = simulate(u_full, mask)
    for mode in ("agc", "fixed"):
        for bits in (4, 5, 6, 7, 8, 10, 12):
            Xq = quantise(X, bits, mode)
            out["adc"].append(dict(mode=mode, bits=bits, mc=memory_capacity(Xq, u),
                                   narma=narma10(Xq, u)))
    out["adc"].append(dict(mode="none", bits=None, mc=memory_capacity(X, u), narma=narma10(X, u)))

    for s in range(1, 9):
        m = make_mask(N, seed=s)
        X = simulate(u_full, m, seed=s)
        out["seeds"].append(dict(seed=s, mc=memory_capacity(X, u), narma=narma10(X, u)))

    print(json.dumps({k: out[k] for k in ("architectures", "seeds")}, indent=1))
    json.dump(out, open("reservoir_results.json", "w"), indent=1)

if __name__ == "__main__":
    main()
