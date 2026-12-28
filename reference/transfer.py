"""Nested-mesh comparisons. Lift the entire coarse retained subspace to the fine grid."""

import numpy as np
from scipy.linalg import eigh
from scipy import sparse
from coupled import Process, sample, spectrum
from mesh import save


def interpolation(k):
    # Piecewise linear along the a--c diagonal of each chart square.
    m = k + 1
    n = 2 * k + 1
    i, j = np.indices((n, n))
    u = i // 2 * m + j // 2
    v = u + (i % 2) * m + j % 2
    return sparse.coo_matrix(
        (
            np.full(2 * n * n, 0.5),
            (np.tile(np.arange(n * n), 2), np.r_[u.ravel(), v.ravel()]),
        ),
        shape=(n * n, m * m),
    ).tocsr()


def run():
    rows = []
    for shape, k, mu in [("hook", k, 0.058) for k in (4, 6, 8, 10, 12)] + [
        ("pocket", 8, 0.058),
        ("hook", 8, 0.0),
        ("hook", 14, 0.058),
        ("hook", 16, 0.058),
    ]:
        co = Process(sample(shape, k), mu=mu)
        fi = Process(sample(shape, 2 * k), mu=mu)
        cy, C = co.evolve(linearize=True)
        fy, M = fi.evolve(linearize=True)
        ss, Us = spectrum(C)
        G = M @ M.T
        fs = np.sqrt(np.maximum(0, eigh(G, eigvals_only=True)[::-1]))
        P = interpolation(k)
        Q = (P.toarray() * np.sqrt(fi.p.w)[:, None]) / np.sqrt(co.p.w)

        def lift(V):
            X = np.moveaxis(V.reshape(len(V), co.n, -1), 1, 0)
            Z = Q @ X.reshape(co.n, -1)
            return np.moveaxis(Z.reshape(fi.n, len(V), -1), 0, 1).reshape(len(V), -1)

        drift = np.linalg.norm(
            (np.vstack([P @ x for x in (cy / co.Wo).reshape(3, -1)]).ravel() * fi.Wo)
            - fy
        )
        for eps in (0.03, 0.026, 0.02):
            r = int(sum(ss > eps))
            V = Us[:, :r].T @ C / ss[:r, None]
            Z = np.linalg.qr(lift(V).T, mode="reduced")[0]
            A = M @ Z
            omitted = np.sqrt(
                max(
                    eigh(
                        G - A @ A.T, eigvals_only=True, subset_by_index=[len(G) - 1] * 2
                    )[0],
                    0,
                )
            )
            rows.append(
                dict(
                    shape=shape,
                    k=k,
                    N_coarse=co.n,
                    N_fine=fi.n,
                    mu=mu,
                    coarse_cut=eps,
                    coarse_rank=r,
                    coarse_drop=ss[r],
                    fine_rank_03=int(sum(fs > 0.03)),
                    best_same_rank=fs[r],
                    lift_residual=omitted,
                    nominal_RMS_change=drift,
                    nominal_relative=drift / np.linalg.norm(fy),
                )
            )
            if eps == 0.03:
                print(
                    shape,
                    k,
                    r,
                    int(sum(fs > 0.03)),
                    round(drift, 7),
                    round(omitted, 6),
                    flush=True,
                )
        save("transfer", rows)
        del M


if __name__ == "__main__":
    run()
