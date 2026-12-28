"""Predict three full 3D snapshots for a small change of the initial material field."""

from pathlib import Path
import numpy as np
from mesh import OUT, Mesh
from coupled import Process


def predict(pack, delta):
    compressed = pack["encoder"] @ (delta * pack["Win"]).ravel()
    weighted = pack["ys"] + pack["decoder"] @ compressed
    h = (weighted / pack["Wout"]).reshape(3, -1)
    x = pack["x"][None] + h[:, :, None] * pack["direction"][None]
    return h, x, compressed, weighted


if __name__ == "__main__":
    pack = np.load(OUT / "hook.npz")
    z = np.zeros_like(pack["Win"])
    z[:, :8] = 0.012 * np.cos(3 * pack["x"][:, 1, None])
    h, x, coef, pred = predict(pack, z)
    np.savez_compressed(
        Path.cwd() / "snapshot.npz",
        times=[0, 1 / 3, 2 / 3, 1],
        positions=np.vstack([pack["x"][None], x]),
        triangles=pack["f"],
        normal_displacement=h,
        coefficients=coef,
    )
    p = Mesh(pack["x"], pack["f"])
    o = Process(p)
    exact = o.evolve(z)
    print(
        "N, r, RMS error, linear budget:",
        p.n,
        len(coef),
        np.linalg.norm(pred - exact),
        0.03 * np.linalg.norm(z * pack["Win"]),
    )
