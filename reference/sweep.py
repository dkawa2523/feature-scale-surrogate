"""Compute all singular values on small meshes. One CPU thread recommended."""

from coupled import Process, spectrum, sample
from mesh import save
from time import perf_counter
import numpy as np

EPS = [0.01, 0.02, 0.03, 0.04]


def run():
    rows = []
    curves = []
    cache = {}

    def case(kind, shape, k, D=8, A=8, mu=0.058, steps=6):
        key = (shape, k, D, A, mu, steps)
        if key not in cache:
            start = perf_counter()
            o = Process(sample(shape, k), D, A, mu=mu, steps=steps)
            y, M = o.evolve(linearize=True)
            ss, U = spectrum(M)
            elapsed = perf_counter() - start
            tab = dict(
                shape=shape,
                k=k,
                N=o.n,
                depth=D,
                energy=A,
                mu=mu,
                steps=steps,
                input_size=M.shape[1],
                output_size=M.shape[0],
                mean_etch=o.p.w @ (y / o.Wo)[-o.n :],
                mean_deposition=o.redep,
                min_etch=o.min_E,
                max_row=o.maxrow,
                norm=np.linalg.norm(y),
                sigma1=ss[0],
                seconds=elapsed,
            )
            for eps in EPS:
                r = int(sum(ss > eps))
                label = str(int(100 * eps))
                tab["r" + label] = r
                tab["first_drop" + label] = ss[r] if r < len(ss) else 0.0
            cache[key] = tab
            curves.extend(
                dict(
                    shape=shape,
                    k=k,
                    depth=D,
                    energy=A,
                    mu=mu,
                    steps=steps,
                    j=i + 1,
                    sigma=x,
                )
                for i, x in enumerate(ss)
            )
            print(
                key,
                tab["r1"],
                tab["r2"],
                tab["r3"],
                tab["r4"],
                round(elapsed, 2),
                flush=True,
            )
        rows.append(dict(case=kind, **cache[key]))
        save("sweep", rows)

    for name in ["pocket", "hook", "slit", "shade"]:
        for k in (
            [4, 6, 8, 10, 12, 16, 20]
            if name in ["pocket", "hook"]
            else [4, 6, 8, 10, 12, 14, 16]
        ):
            case("surface", name, k)
    for n in [2, 4, 8, 16, 32, 64, 128]:
        case("depth", "hook", 8, n, 8)
        case("energy", "hook", 8, 8, n)
    for k in [4, 6, 8, 10, 12, 16, 20]:
        case("no_smoothing", "hook", k, mu=0)
    for k, d in [(4, 4), (6, 6), (8, 8), (10, 12), (12, 16), (16, 24), (20, 32)]:
        case("joint", "hook", k, d, d)
    for t in (3, 6, 12, 24):
        case("steps", "hook", 8, steps=t)
    for name, k in [
        ("pocket", 24),
        ("hook", 24),
        ("slit", 18),
        ("shade", 18),
        ("hook", 28),
        ("hook", 32),
    ]:
        case("surface", name, k)
    save("spectrum", curves)


if __name__ == "__main__":
    run()
