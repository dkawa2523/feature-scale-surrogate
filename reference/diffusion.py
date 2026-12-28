"""Finite-element probe of lateral memory on arbitrary triangular surfaces.

m_t = D Delta_Gamma m - kappa m, height_t = beta m.
Output is a normal displacement with optional heat-kernel readout.
No training trajectories. The worst-case norm is sup_t L2(area-normalized),
for the unit ball of initial material in the SAME norm.
This is a fixed-surface linearization; there is no flight solver here.
"""

import csv
import os

# Limit BLAS only when launched as a standalone experiment.
if __name__ == "__main__":
    for thread_key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[thread_key] = "1"
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

OUT = Path(__file__).resolve().parent / "out"
KAPPA, BETA, T = 0.30, 1.0, 1.0
TOLERANCES = (0.25, 0.12, 0.07)
# (lateral diffusivity, readout smoothing length)
SCENARIOS = ((0.0, 0.0), (0.28, 0.0), (0.0, 0.32))
WIDTH, LENGTH = 3.2, 3.0


def sample_mesh(kind, n):
    """Nested rectangular charts, split on the same diagonal on every level."""
    closed = kind == "torus"
    if closed:
        nr, nc = 3 * n, n
        u, v = np.mgrid[:nr, :nc] * 1.0
        a, b = 2 * np.pi * u / nr, 2 * np.pi * v / nc
        R, r = 0.855, 0.285
        vertices = np.stack(
            [
                1.12 * (R + r * np.cos(b)) * np.cos(a),
                0.90 * (R + r * np.cos(b)) * np.sin(a),
                1.02 * r * np.sin(b),
            ],
            axis=-1,
        )
    elif kind == "trench":
        # Open U-shaped trench. Its unfolded intrinsic metric is exactly
        # that of a WIDTH x LENGTH rectangle, with no-flux boundaries.
        assert n % 4 == 0
        nr = nc = n
        u, v = np.mgrid[: nr + 1, : nc + 1] * 1.0
        s = WIDTH * u / nr
        w = WIDTH / 4
        vertices = np.stack(
            [
                np.clip(s - w, 0, 2 * w),
                LENGTH * v / nc,
                np.abs(s - 2 * w).clip(min=w) - w,
            ],
            axis=-1,
        )
    else:
        raise ValueError(kind)
    ids = np.arange(vertices.shape[0] * vertices.shape[1]).reshape(vertices.shape[:2])
    if closed:
        ids = np.pad(ids, ((0, 1), (0, 1)), mode="wrap")
    i, j, k, l = ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]
    faces = np.concatenate(
        [
            np.stack([i, j, k], axis=-1).reshape(-1, 3),
            np.stack([i, k, l], axis=-1).reshape(-1, 3),
        ]
    )
    return vertices.reshape(-1, 3), faces


def fem(vertices, faces):
    """P1 triangle stiffness K and consistent area mass M, natural Neumann edges."""
    p = np.asarray(vertices)[faces]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    twice_area = np.linalg.norm(normal, axis=1)
    if np.any(twice_area <= 0):
        raise ValueError("degenerate triangle")
    # Rotating each opposite edge by 90 degrees in the triangle plane
    # preserves pairwise inner products of its P1 gradients.
    edges = p[:, [2, 0, 1]] - p[:, [1, 2, 0]]
    ke = (edges @ edges.swapaxes(1, 2)) / (2 * twice_area[:, None, None])
    me = twice_area[:, None, None] * (np.ones((3, 3)) + np.eye(3)) / 24
    row = np.repeat(faces, 3, axis=1).ravel()
    col = np.tile(faces, (1, 3)).ravel()

    def assemble(arr):
        return sparse.coo_matrix(
            (arr.ravel(), (row, col)), shape=(len(vertices), len(vertices))
        ).tocsc()

    return assemble(ke), assemble(me)


def spectrum(vertices, faces, k=64):
    """Low Laplace-Beltrami modes. Shift is strictly negative to keep constants."""
    K, M = fem(vertices, faces)
    k = min(k, len(vertices) - 2)
    rng = np.random.default_rng(931)
    values = eigsh(
        K,
        k=k,
        M=M,
        sigma=-0.4,
        which="LM",
        tol=1e-10,
        return_eigenvectors=False,
        v0=rng.standard_normal(len(vertices)),
    )
    values.sort()
    assert abs(values[0]) < 1e-8
    values[0] = 0
    return values, float(M.sum())


def gains(lam, D, length):
    a = KAPPA + D * lam
    # Monotone in t, so sup_[0,T] operator truncation error attained at T.
    return abs(BETA) * (-np.expm1(-a * T)) / a * np.exp(-0.5 * length**2 * lam)


def effective(lam, N, D, length, tol):
    s = gains(lam, D, length)
    if D == length == 0:
        if s[0] > tol:
            return N, float(s[0]), 0.0
        return 0, 0.0, float(s[0])
    if s[-1] > tol:
        raise ValueError("increase eigenvalue count beyond the threshold crossing")
    r = int(np.sum(s > tol))
    return r, float(s[r - 1] if r else 0), float(s[r])


def main():
    OUT.mkdir(exist_ok=True)
    records, modes = [], []
    ij = np.arange(100)
    rect = np.sort(
        (np.pi**2 * ((ij / WIDTH) ** 2 + (ij[:, None] / LENGTH) ** 2)).ravel()
    )
    for kind, levels in [("trench", (8, 16, 32, 64, 128)), ("torus", (8, 16, 32, 64))]:
        runs = []
        for n in levels:
            v, f = sample_mesh(kind, n)
            lam, area = spectrum(v, f)
            runs.append((n, len(v), len(f), lam, area))
        ref = rect if kind == "trench" else runs[-1][3]
        for n, N, nf, lam, area in runs:
            if kind == "trench":
                # Nested conforming triangulations of an intrinsically flat
                # rectangle. Ritz eigenvalues are upper bounds.
                assert abs(area - WIDTH * LENGTH) < 1e-10
                assert np.all(lam[1:] >= ref[1 : len(lam)] * (1 - 1e-8))
            for ix, ev in enumerate(lam):
                modes.append(
                    {
                        "shape": kind,
                        "n": n,
                        "N": N,
                        "mode": ix,
                        "eigen": ev,
                        "reference": ref[ix],
                    }
                )
            e40 = np.max(np.abs(lam[1:41] / ref[1:41] - 1))
            ranks = []
            for D, length in SCENARIOS:
                for eps in TOLERANCES:
                    r, sr, st = effective(lam, N, D, length, eps)
                    rref = (
                        "infinite"
                        if D == length == 0
                        else effective(ref, N, D, length, eps)[0]
                    )
                    assert sr > eps >= st
                    if kind == "trench" and n == levels[-1] and D + length > 0:
                        assert r == rref
                    records.append(
                        {
                            "shape": kind,
                            "n": n,
                            "N": N,
                            "triangles": nf,
                            "area": area,
                            "D": D,
                            "readout_length": length,
                            "epsilon": eps,
                            "rank": r,
                            "retained_min": sr,
                            "omitted_max": st,
                            "reference_rank": rref,
                            "reference": "analytic" if kind == "trench" else "finest",
                            "max_first40_relative_eigen_error": e40,
                        }
                    )
                    ranks.append(r)
            print(kind, n, N, ranks, round(e40, 5), flush=True)
    for suffix, data in [("", records), ("_spectrum", modes)]:
        with (OUT / ("diffusion" + suffix + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
