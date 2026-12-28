"""Physics-derived Jacobian for a coupled moving mesh. No full response labels are used."""

import numpy as np
from scipy.linalg import inv, eigh
from mesh import sample


class Process:
    def __init__(self, p, D=8, A=8, steps=6, mu=0.058, rho=0.68, r=0.52, eta=0.4):
        self.p = p
        self.D = D
        self.A = A
        self.n = p.n
        n = p.n
        self.dt = dt = 1 / steps
        self.steps = steps
        assert steps % 3 == 0
        self.mu = mu
        self.rho = rho
        self.r = r
        self.eta = eta
        self.km = 0.08
        self.kb = 0.04
        self.kd = 2.2
        self.decay = 0.75
        self.Wi = np.sqrt(p.w[:, None] * np.r_[np.ones(D) / D, 1, np.ones(A) / A])
        self.Wo = np.sqrt(np.tile(p.w, 3) / 3)
        self.S = (
            inv(np.diag(p.mass) + dt * mu * p.K.toarray()) * p.mass
            if mu > 0
            else np.eye(n)
        )
        z = (np.arange(D) + 0.5) / D
        e = (np.arange(A) + 0.5) / A
        self.e = e
        self.z = z
        self.W = np.exp(-z / 0.1)
        self.W /= self.W.sum()
        self.P = 0.5 * np.exp(-z[None, :] / (0.04 + 0.5 * e[:, None])) / A
        self.y = (0.02 + 0.10 * e**2) / A
        diff = np.diff(np.eye(D), axis=0)
        self.R = inv((1 + 0.45 * dt) * np.eye(D) + dt * 0.04 * (diff.T @ diff) * D**2)

    def source(self, j, recipe):
        u = [(0.84, -0.35), (1.25, 0.53), (0.92, 0.1)]
        if recipe == "reverse":
            u = u[::-1]
        if recipe == "pulse":
            u = [(1.42, 0.65), (0.71, -0.44), (1.14, 0.51)]
        scale, hard = u[3 * j // self.steps]
        return scale * (1 + hard * (2 * self.e - 1))

    def evolve(
        self,
        delta=None,
        recipe="base",
        linearize=False,
        bounces=None,
        update_mask=False,
        all_times=False,
        tape_only=False,
    ):
        p = self.p
        n = self.n
        D = self.D
        dt = self.dt
        rho, r, eta = self.rho, self.r, self.eta
        if delta is None:
            delta = np.zeros_like(self.Wi)
        if linearize and (update_mask or np.any(delta)):
            raise ValueError("linearize requires nominal input and frozen visibility")
        m = 0.15 + delta[:, :D]
        b = 0.08 + delta[:, D]
        c = delta[:, D + 1 :]
        h = np.zeros(n)
        tape = []
        out = []
        self.maxrow = 0
        self.redep = 0
        self.min_E = np.inf
        self.events = 0
        for j in range(self.steps):
            s = self.source(j, recipe)
            if update_mask:
                from mesh import shade

                original = p.vis
                p.vis = shade(p.positions(h))
                self.events += np.count_nonzero(p.vis != original) // 2
            G, area, geom = p.geo(h)
            if update_mask:
                p.vis = original
            self.maxrow = max(self.maxrow, G.sum(1).max())
            env = 1 - G.sum(1)
            if bounces is None:
                U = inv(np.eye(n) - rho * G)
                Q = inv(np.eye(n) - r * G)
                L = U * env
                a = L.sum(1)
                incoming = a[:, None] * s + L @ c
            else:
                assert not linearize
                src = env[:, None] * (s + c)
                incoming = src.copy()
                for _ in range(bounces):
                    incoming = src + rho * (G @ incoming)
            E = incoming @ self.y + self.km * (m @ self.W) - self.kb * b
            if bounces is None:
                X = Q @ (G @ (eta * E))
            else:
                src = G @ (eta * E)
                X = src.copy()
                for _ in range(bounces):
                    X = src + r * (G @ X)
            dep = (1 - r) * X
            self.redep += dt * (p.w @ dep)
            self.min_E = min(self.min_E, E.min())
            if linearize:
                dg = p.derivative(geom, G, area)
                H = U @ dg(rho * a - 1)
                T = (1 - r) * eta * (Q @ G)
                B = (1 - r) * Q @ dg(eta * E + r * X)
                tape.append((s, H, L, T, B))
            h = self.S @ (h + dt * (E - dep))
            b = (1 - dt * self.decay) * b + dt * self.kd * dep
            m = (m + dt * (incoming @ self.P)) @ self.R
            if all_times or (j + 1) % (self.steps // 3) == 0:
                out.append(h.copy())
        y = np.concatenate(out) * np.sqrt(np.tile(p.w, len(out)) / len(out))
        if tape_only:
            assert linearize and not all_times
            return y, tape
        if not linearize:
            return y
        skip = 1 if all_times else self.steps // 3
        return y, np.sqrt(3 / len(out)) * np.vstack(
            [self.reverse(tape[:j]) for j in range(skip, self.steps + 1, skip)]
        )

    def reverse(self, tape):
        """Rows are output covectors. Depth covectors are separable sums."""
        n = self.n
        dt = self.dt
        lh = np.eye(n)
        lb = np.zeros_like(lh)
        lm = []
        gc = np.zeros((n, n, self.A))
        for s, H, L, T, B in tape[::-1]:
            ls = lh @ self.S
            ld = dt * (self.kd * lb - ls)
            le = dt * ls + ld @ T
            lh = ls + ld @ B + ((s @ self.y) * le) @ H
            lb = lb * (1 - dt * self.decay) - self.kb * le
            gc += (le @ L)[:, :, None] * self.y
            lm = [(N, self.R @ d) for N, d in lm]
            for N, d in lm:
                g = dt * (self.P @ d)
                lh += (s @ g) * (N @ H)
                gc += (N @ L)[:, :, None] * g
            lm.append((self.km * le, self.W))
        gm = sum(N[:, :, None] * d for N, d in lm)
        full = np.concatenate([gm, lb[:, :, None], gc], axis=-1)
        return (full / self.Wi).reshape(n, -1) * self.Wo[:n, None]


def spectrum(M):
    l, U = eigh(M @ M.T)
    return np.sqrt(np.maximum(l[::-1], 0)), U[:, ::-1]


def encoder(M, eps):
    s, U = spectrum(M)
    r = int(sum(s > eps))
    V = U[:, :r].T @ M / s[:r, None]
    return s, U[:, :r], V


if __name__ == "__main__":
    for shape in ["pocket", "hook", "slit", "shade"]:
        for k in (4, 8, 10):
            obj = Process(sample(shape, k))
            y, M = obj.evolve(linearize=True)
            v = np.random.default_rng(41).normal(size=obj.Wi.shape)
            d = M @ (v * obj.Wi).ravel()
            t = 1.0e-6
            diff = (obj.evolve(t * v) - obj.evolve(-t * v)) / (2 * t)
            s, U = spectrum(M)
            print(
                shape,
                k,
                obj.n,
                round(np.linalg.norm(y), 5),
                round(s[0], 5),
                [int((s > eps).sum()) for eps in (0.002, 0.005, 0.01, 0.02, 0.03)],
                "fd",
                float("%.2g" % (np.linalg.norm(d - diff) / np.linalg.norm(d))),
            )
