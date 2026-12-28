"""Geometry operators on an oriented triangle mesh. Units are dimensionless."""

import numpy as np
from pathlib import Path
from scipy import sparse

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
import csv


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def join(charts):
    v = []
    f = []
    n = 0
    for X, reverse in charts:
        ids = np.arange(np.prod(X.shape[:2])).reshape(X.shape[:2]) + n
        a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]
        face = np.concatenate(
            [np.stack(z, -1).reshape(-1, 3) for z in [(a, b, c), (a, c, d)]]
        )
        f.append(face[:, ::-1] if reverse else face)
        v.append(X.reshape(-1, 3))
        n += X.size // 3
    return np.vstack(v), np.vstack(f)


def example(kind, k, gap=0.59):
    u, v = np.meshgrid(
        np.linspace(-1, 1, k + 1), np.linspace(-1, 1, k + 1), indexing="ij"
    )

    def pts(x, y, z):
        return np.stack([x, y, z], -1)

    if kind == "hook":
        a = u * 2.04
        # Concave elliptic cylindrical trench wrapping over 180 degrees.
        return join(
            [(pts(0.65 * np.sin(a) + 0.14 * v, v, -0.58 * np.cos(a) + 0.08 * v), False)]
        )
    if kind == "pocket":
        return join(
            [
                (
                    pts(
                        0.91 * u + 0.18 * v,
                        0.72 * v,
                        0.28 * u * u + 0.36 * v * v + 0.1 * u * v + 0.03 * u**3,
                    ),
                    False,
                )
            ]
        )
    if kind in ["slit", "shade"]:
        bottom = pts(0.86 * u + 0.1 * v, 0.78 * v, 0 * u * v)
        top = pts(0.77 * u + 0.13, 0.74 * v - 0.08, gap + 0.07 * u + 0.04 * v)
        layers = [(bottom, False), (top, True)]
        if kind == "shade":
            # External exchange sheet (absorbs byproducts and supplies incident flux) implemented as a visibility mask.
            pass
        return join(layers)
    raise ValueError(kind)


def tri_data(x, F):
    a, b, c = x[F].transpose(1, 0, 2)
    oriented = np.cross(b - a, c - a) / 6
    vectors = np.zeros_like(x)
    mass = np.zeros(len(x))
    for t in F.T:
        np.add.at(vectors, t, oriented)
        np.add.at(mass, t, np.linalg.norm(oriented, axis=1))
    if min(mass.min(), np.linalg.norm(vectors, axis=1).min()) < 1e-12:
        raise ValueError("degenerate vertex")
    return vectors, mass


def stiffness(x, F):
    row = []
    col = []
    val = []
    for i, j, k in (F.T, np.roll(F.T, 1, axis=0), np.roll(F.T, 2, axis=0)):
        a = x[j] - x[i]
        b = x[k] - x[i]
        w = 0.5 * np.sum(a * b, axis=1) / np.linalg.norm(np.cross(a, b), axis=1)
        row.extend([j, k, j, k])
        col.extend([j, k, k, j])
        val.extend([w, w, -w, -w])
    return sparse.coo_matrix(
        (np.concatenate(val), (np.concatenate(row), np.concatenate(col))),
        shape=(len(x),) * 2,
    ).tocsc()


def visibility(x, faces):
    """Open-segment triangle intersection on small meshes, fixed during one linearization."""
    n = len(x)
    vis = np.ones((n, n), bool)
    for i in range(n):
        a, b, c = x[faces].transpose(1, 0, 2)
        p = b - a
        q = c - a
        r = x[i] - a
        normal = np.cross(p, q)
        num = np.sum(-r * normal, 1)
        ids = np.flatnonzero(abs(num) > 1e-11)
        if not len(ids):
            continue
        vec = x[i + 1 :] - x[i]
        den = vec @ normal[ids].T
        with np.errstate(invalid="ignore", divide="ignore"):
            tau = num[ids] / den
            u = (vec @ np.cross(r, q)[ids].T) / den
            v = (vec @ np.cross(p, r)[ids].T) / den
        cut = (
            (tau > 1e-8)
            & (tau < 1 - 1e-8)
            & (u >= -1e-10)
            & (v >= -1e-10)
            & (u + v <= 1 + 1e-10)
        ).any(1)
        vis[i, i + 1 :] = ~cut
        vis[i + 1 :, i] = ~cut
    return vis


def shade(x):
    r = x[None, :, 2] - x[:, None, 2]
    t = (0.29 - x[:, None, 2]) / np.where(abs(r) > 1e-12, r, 1)
    a = x[:, None, 0] * (1 - t) + x[None, :, 0] * t
    b = x[:, None, 1] * (1 - t) + x[None, :, 1] * t
    return ~(
        (t > 0)
        & (t < 1)
        & (abs(r) > 1e-12)
        & (abs(a - 0.1 * b) < 0.19)
        & (abs(b) < 0.42)
    )


class Mesh:
    def __init__(self, vertices, faces, vis=None):
        self.x = np.asarray(vertices, float)
        self.F = np.asarray(faces, int)
        self.n = len(vertices)
        v, self.mass = tri_data(self.x, self.F)
        self.dir = (
            -v / np.linalg.norm(v, axis=1)[:, None]
        )  # positive etch into material
        self.w = self.mass / self.mass.sum()
        self.K = stiffness(self.x, self.F)
        self.vis = visibility(self.x, self.F) if vis is None else vis

    def positions(self, h):
        return self.x + self.dir * h[:, None]

    def geo(self, h):
        x = self.positions(h)
        v, _ = tri_data(x, self.F)
        area = np.linalg.norm(v, axis=1)
        ds = [a[None, :] - a[:, None] for a in x.T]
        r2 = sum(t * t for t in ds) + np.eye(self.n)
        l = sum(t * z[:, None] for t, z in zip(ds, v.T))
        r = -l.T  # d dot v(j)
        pos = (l > 1.0e-12) & (r < -1.0e-12) & self.vis
        fac = pos * (-1 / np.pi) / (area[:, None] * r2**2)
        G = fac * l * r
        if G.sum(1).max() >= 1:
            raise ValueError("inadequate view-factor quadrature")
        return G, area, (x, v, ds, r2, l, r, fac)

    def derivative(self, geom, G, area):
        # Sparse map from normal displacements to sums of triangle area normals.
        x, v, ds, r2, l, r, fac = geom
        I = self.F.T
        blocks = []
        for a, b, c in (I, np.roll(I, -1, axis=0), np.roll(I, -2, axis=0)):
            blocks.append(np.cross(self.dir[a], x[b] - x[c]) / 6)
        dv = np.concatenate(blocks)
        ii = np.tile(self.F.ravel(), 3)
        jj = np.repeat(I.ravel(), 3)
        V = [
            sparse.coo_matrix((z, (ii, jj)), shape=G.shape).tocsr()
            for z in np.repeat(dv, 3, axis=0).T
        ]

        def action(q):
            y = G @ q
            J = np.zeros_like(G)
            di = np.diag_indices(len(x))
            for k, t in enumerate(ds):
                u = self.dir[:, k]
                P = (fac * (v[:, k, None] * r + v[None, :, k] * l) - 4 * G * t / r2) * q
                J += P * u
                J[di] -= P.sum(1) * u
                W = (fac * t * l) * q
                W[di] += (fac * r * t) @ q - y * v[:, k] / (area**2)
                J += W @ V[k]
            return J

        return action


def sample(name, k):
    x, f = example(name, k)
    mask = shade(x) if name == "shade" else np.ones((len(x), len(x)), bool)
    return Mesh(x, f, mask)
