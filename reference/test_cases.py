"""Separate nonlinear tests on inputs not used in the spectral analysis."""

from coupled import Process, encoder, sample, spectrum
from mesh import save, OUT
from scipy.linalg import eigh
import numpy as np
from time import perf_counter

EPS = 0.03


def norm(v):
    return float(np.linalg.norm(v))


def timed(f, it):
    f()
    times = []
    for _ in range(7):
        t = perf_counter()
        for i in range(it):
            f()
        times.append((perf_counter() - t) / it)
    return float(np.median(times))


def run():
    rng = np.random.default_rng(1409)
    cases = []
    metrics = []
    checks = []
    recipe = []
    qualities = []
    for shape, k in [("pocket", 10), ("hook", 12), ("slit", 8), ("shade", 8)]:
        o = Process(sample(shape, k))
        n = o.n
        start = perf_counter()
        y, M = o.evolve(linearize=True)
        s, U, V = encoder(M, EPS)
        r = len(V)
        F = U * s[:r]
        prep = perf_counter() - start
        np.savez_compressed(
            OUT / (shape + ".npz"),
            x=o.p.x,
            f=o.p.F,
            direction=o.p.dir,
            Win=o.Wi,
            Wout=o.Wo,
            ys=y,
            decoder=F,
            encoder=V,
            s=s,
        )
        reverse = o.evolve(recipe="reverse", linearize=True)[1]
        pulse = o.evolve(recipe="pulse", linearize=True)[1]
        stack = np.vstack([M, reverse, pulse]) / np.sqrt(3)
        ss, Us = spectrum(stack)

        def upper(A, W):
            R = A - (A @ W.T) @ W
            return np.sqrt(
                eigh(R @ R.T, eigvals_only=True, subset_by_index=[3 * n - 1] * 2)[0]
            )

        lb = int((ss > EPS).sum())
        ub = int((ss > EPS / np.sqrt(3)).sum())
        Vjoint = (Us[:, :ub].T @ stack) / ss[:ub, None]
        for name, A in zip(["base", "reverse", "pulse"], [M, reverse, pulse]):
            recipe.append(
                dict(
                    shape=shape,
                    recipe=name,
                    individual_rank=int((spectrum(A)[0] > EPS).sum()),
                    base_rank=r,
                    base_worst=upper(A, V),
                    joint_lower=lb,
                    joint_upper=ub,
                    joint_worst=upper(A, Vjoint),
                )
            )
        # Same number of scalar inputs, geometry-only modes x local leading channel.
        _, L = eigh(o.p.K.toarray(), np.diag(o.p.mass))
        L = L.T * np.sqrt(o.p.mass)
        C = M.reshape(-1, o.Wi.shape[1])
        _, ch = eigh(C.T @ C)
        ch = ch[:, ::-1].T

        def lap(nch):
            B = np.stack([np.outer(L[i // nch], ch[i % nch]).ravel() for i in range(r)])
            return upper(M, B)

        # Separate cutoff in each local physical variable without spatial truncation.
        for comp, sl in [("material", slice(0, o.D)), ("energy", slice(o.D + 1, None))]:
            a = M.reshape(len(M), n, -1)[:, :, sl]
            c = a.reshape(-1, a.shape[-1])
            _, v = eigh(c.T @ c)
            for j in [0, 1, 2, 3]:
                Q = v[:, v.shape[1] - j :]
                er = (c - (c @ Q) @ Q.T).reshape(len(M), -1)
                worst = np.sqrt(
                    eigh(er @ er.T, eigvals_only=True, subset_by_index=[3 * n - 1] * 2)[
                        0
                    ]
                )
                qualities.append(
                    dict(shape=shape, block=comp, components=j, worst=worst)
                )

        def add(kind, vec):
            z = vec.ravel() / norm(vec)
            delta = z.reshape(o.Wi.shape) / o.Wi
            for amp in [0.005, 0.015]:
                pert = amp * delta
                ref = o.evolve(pert) - y
                proj = amp * (F @ (V @ z))
                direct = amp * (M @ z)
                cases.append(
                    dict(
                        shape=shape,
                        id=len(cases),
                        direction=kind,
                        amplitude=amp,
                        worst_point_input=np.max(abs(pert)),
                        min_m=0.15 + pert[:, : o.D].min(),
                        min_b=0.08 + pert[:, o.D].min(),
                        min_E=o.min_E,
                        true_change=norm(ref),
                        truncation=norm(direct - proj),
                        taylor=norm(ref - direct),
                        total=norm(ref - proj),
                        max_local=np.max(abs((ref - proj) / o.Wo)),
                        budget=EPS * amp,
                    )
                )

        # First omitted direction and retained leading direction.
        for j, label in [(0, "first"), (r, "first_omitted")]:
            v = (M.T @ spectrum(M)[1][:, j]) / s[j]
            if v.reshape(o.Wi.shape)[:, o.D].sum() < 0:
                v = -v
            add(label, v)
        for _ in range(12):
            add("white", rng.normal(size=o.Wi.shape) * o.Wi)
            add("smooth", (L[:10].T @ rng.normal(size=(10, 3)) @ ch[:3]))
        v = rng.normal(size=o.Wi.shape)
        v /= norm(o.Wi * v)
        d = M @ (o.Wi * v).ravel()
        for eps in (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
            diff = (o.evolve(eps * v) - o.evolve(-eps * v)) / (2 * eps)
            checks.append(
                dict(shape=shape, step=eps, relative=norm(diff - d) / norm(d))
            )
        g, a, _ = o.p.geo(np.zeros(n))
        ref = o.evolve()
        dy = norm(o.evolve(bounces=0) - ref)
        d2 = norm(o.evolve(bounces=2) - ref)
        dsh = norm(o.evolve(update_mask=True) - ref) if shape == "shade" else 0
        events = o.events
        tf = timed(lambda: o.evolve(0.005 * v), 2)
        tw = (v * o.Wi).ravel() * 0.005
        tr = timed(lambda: y + F @ (V @ tw), 80)
        cases1 = [
            c
            for c in cases
            if c["shape"] == shape
            and c["amplitude"] == 0.015
            and c["direction"] in ["white", "smooth"]
        ]
        metrics.append(
            dict(
                shape=shape,
                N=n,
                r=r,
                sigma_next=s[r],
                laplace1=lap(1),
                laplace2=lap(2),
                recompute_visibility=dsh,
                changed_edges=events,
                zero_bounce=dy,
                two_bounce=d2,
                reciprocity=abs(a[:, None] * g - (a[:, None] * g).T).max(),
                prep_s=prep,
                solve_s=tf,
                project_s=tr,
                ratio=tf / tr,
                breakeven=int(np.ceil(prep / (tf - tr))),
                max_err_random=max(c["total"] for c in cases1),
                max_err_point=max(c["max_local"] for c in cases1),
            )
        )
        print(shape, metrics[-1], flush=True)
    save("nonlinear", cases)
    save("checks", checks)
    save("validation", metrics)
    save("recipes", recipe)
    save("channels", qualities)


if __name__ == "__main__":
    run()
