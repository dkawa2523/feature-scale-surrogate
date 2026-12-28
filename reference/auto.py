"""Auto-select physics-sensitive input directions without building the full space-time Jacobian.
The small benchmark still assembles dense single-flight and local geometry operators.
"""

import numpy as np
from scipy.special import ndtri
from scipy.sparse.linalg import LinearOperator, eigsh
from coupled import Process, spectrum, sample
from extras import skew
from mesh import save
from time import perf_counter


class Actions:
    # API accepts columns of probes. Internal arrays (batch,n,channel) or (batch,n).
    def __init__(self, o):
        self.o = o
        self.y, self.tape = o.evolve(linearize=True, tape_only=True)
        self.calls = 0

    def forward(self, z):
        o = self.o
        dt = o.dt
        d = z.T.reshape(-1, o.n, o.D + 1 + o.A) / o.Wi
        h = np.zeros_like(d[:, :, 0])
        b = d[:, :, o.D]
        m = d[:, :, : o.D]
        c = d[:, :, o.D + 1 :]
        self.calls += len(h)
        out = []
        for j, (s, H, L, T, B) in enumerate(self.tape):
            a = (h @ H.T)[:, :, None] * s + L @ c
            E = a @ o.y + o.km * (m @ o.W) - o.kb * b
            dep = E @ T.T + h @ B.T
            h = (h + dt * (E - dep)) @ o.S.T
            b = (1 - dt * o.decay) * b + dt * o.kd * dep
            m = (m + dt * (a @ o.P)) @ o.R
            if (j + 1) % (o.steps // 3) == 0:
                out.append(h)
        return (np.hstack(out) * o.Wo).T

    def adjoint(self, z):
        o = self.o
        dt = o.dt
        d = (z.T.reshape(-1, 3 * o.n) * o.Wo).reshape(-1, 3, o.n)
        h = np.zeros_like(d[:, 0])
        b = np.zeros_like(h)
        self.calls += len(h)
        m = np.zeros((*h.shape, o.D))
        c = np.zeros((*h.shape, o.A))
        for j in range(o.steps - 1, -1, -1):
            if (j + 1) % (o.steps // 3) == 0:
                h = h + d[:, 3 * (j + 1) // o.steps - 1, :]
            s, H, L, T, B = self.tape[j]
            ls = h @ o.S
            ld = dt * (o.kd * b - ls)
            le = dt * ls + ld @ T
            lm = m @ o.R.T
            la = le[:, :, None] * o.y + dt * (lm @ o.P.T)
            m = lm + o.km * le[:, :, None] * o.W
            b = b * (1 - dt * o.decay) - o.kb * le
            h = ls + ld @ B + (la @ s) @ H
            c += L.T @ la
        return (
            (np.concatenate([m, b[:, :, None], c], axis=-1) / o.Wi)
            .reshape(len(h), -1)
            .T
        )


def certificate(a, Z, rng, fail, m=12, q=5):
    # R=M(I-Z Z^T).  Use independent standard normal probes on output.
    def back(x):
        g = a.adjoint(x)
        return g - Z @ (Z.T @ g)

    v = rng.normal(size=(len(a.y), m))
    for _ in range(q):
        v = a.forward(back(v))
    c = ndtri((1 + fail ** (1 / m)) / 2)
    return (np.linalg.norm(back(v), axis=0).max() / c) ** (1 / (2 * q + 1))


def auto(o, eps=0.03, delta=0.001, seed=942):
    a = Actions(o)
    rng = np.random.default_rng(seed)
    n = len(a.y)

    def gram(v):
        return a.forward(a.adjoint(v)).reshape(v.shape)

    H = LinearOperator((n, n), matvec=gram, dtype=float)
    k = min(16, n - 1)
    hist = []
    while True:
        l, u = eigsh(H, k=k, which="LA", tol=1.0e-8, v0=rng.normal(size=n))
        if l.min() <= eps**2 or k == n - 1:
            break
        k = min(n - 1, 2 * k)
    r = int(sum(l > eps**2))
    for attempt in range(10):
        if r > k:
            k = min(n - 1, max(k * 2, r))
            l, u = eigsh(H, k=k, which="LA", tol=1.0e-8, v0=rng.normal(size=n))
        if r > k:
            break
        Z = np.linalg.qr(a.adjoint(u[:, ::-1][:, :r]), mode="reduced")[0]
        bound = certificate(a, Z, rng, delta / 10)
        hist.append((r, bound))
        if bound <= eps:
            return a, Z, hist
        r += max(4, int(np.ceil(0.12 * r)))
    raise RuntimeError("not certified, use the unreduced solver")


def run():
    out = []
    for name, k in [("hook", 12), ("slit", 8), ("skew", 14), ("shade", 8)]:
        p = skew(k) if name == "skew" else sample(name, k)
        o = Process(p)
        t = perf_counter()
        a, Z, hist = auto(o)
        F = a.forward(Z)
        tt = perf_counter() - t
        calls = a.calls
        # Only NOW build a full Jacobian for diagnostic tests, independent of the selection.
        _, M = o.evolve(linearize=True)
        s, U = spectrum(M)
        r = int(sum(s > 0.03))
        V = U[:, :r].T @ M / s[:r, None]
        R = M - F @ Z.T
        b = spectrum(R)[0][0]
        point_err = max(np.linalg.norm(M - (M @ V.T) @ V, axis=1) / o.Wo)
        # Same SVD order extended to a sufficient rank for the pointwise operator bound.
        # Use a direct reverse cumulative sum of squared discarded modes.
        tail = (
            np.sqrt(np.cumsum(((U * s)[:, ::-1]) ** 2, axis=1)[:, ::-1]) / o.Wo[:, None]
        )
        lb = int(np.sum(np.cumsum(s[::-1] ** 2) > 0.03**2))
        rp = int(np.sum(np.max(tail, axis=0) > 0.03))
        g = np.random.default_rng(546)
        x = g.normal(size=(M.shape[1], 5))
        y = g.normal(size=(len(M), 5))
        check = max(
            np.linalg.norm(a.forward(x) - M @ x) / np.linalg.norm(M @ x),
            np.linalg.norm(a.adjoint(y) - M.T @ y) / np.linalg.norm(M.T @ y),
        )
        assert check < 1.0e-10 and b < 0.03
        out.append(
            dict(
                shape=name,
                N=o.n,
                rms_rank=r,
                point_lower=lb,
                point_worst_at_rms_rank=point_err,
                point_sufficient=rp,
                acquired=Z.shape[1],
                upper=hist[-1][1],
                actual=b,
                calls=calls,
                seconds=tt,
                action_error=check,
                history=" ".join(f"{j}/{v:.7f}" for j, v in hist),
            )
        )
        print(name, r, rp, hist, b, check, flush=True)
        save("auto", out)


if __name__ == "__main__":
    run()
