"""Fast audit of distributed results, plus a live arbitrary-mesh and adjoint test."""

import csv
import numpy as np
from mesh import OUT, visibility
from extras import skew
from coupled import Process
from auto import Actions


def rows(name, **conditions):
    with (OUT / (name + ".csv")).open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if all(r[k] == str(v) for k, v in conditions.items())
        ]


def run():
    triangle = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0.25, 0.25, 1],
            [0.25, 0.25, -1],
            [0.25, 0.25, 2.0],
        ]
    )
    vis = visibility(triangle, np.array([[0, 1, 2]]))
    assert not vis[3, 4] and vis[3, 5] and np.all(vis == vis.T)
    o = Process(skew(6))
    a = Actions(o)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(o.Wi.size, 3))
    y = rng.normal(size=(o.Wo.size, 3))
    np.testing.assert_allclose(
        np.vdot(a.forward(x), y), np.vdot(x, a.adjoint(y)), rtol=1.0e-10
    )
    z = x[:, 0].reshape(o.Wi.shape) / o.Wi
    z /= np.linalg.norm(o.Wi * z)
    y0 = o.evolve()
    d = a.forward((z * o.Wi).ravel()).ravel()
    t = 1.0e-6
    assert np.linalg.norm(
        (o.evolve(z * t) - o.evolve(-z * t)) / (2 * t) - d
    ) < 1.0e-5 * np.linalg.norm(d)
    assert np.allclose(a.y, y0)
    assert [
        int(r["rank"]) for r in rows("diffusion", shape="trench", D=0.28, epsilon=0.07)
    ] == [32, 39, 43, 45, 45]
    assert [int(r["r3"]) for r in rows("sweep", case="joint")] == [
        25,
        45,
        44,
        37,
        33,
        31,
        30,
    ]
    assert rows("sweep", case="surface", shape="hook", k=32)[0]["r3"] == "28"
    assert all(r["r3"] == r["N"] for r in rows("sweep", case="no_smoothing"))
    assert len(rows("auto")) == 4
    for r in rows("auto"):
        assert float(r["actual"]) <= float(r["upper"]) <= 0.03
        assert int(r["point_lower"]) <= int(r["point_sufficient"])
    assert len(rows("nonlinear")) == 208
    for r in rows("nonlinear"):
        assert (
            float(r["total"]) <= float(r["budget"])
            and min(float(r[t]) for t in ["min_m", "min_b", "min_E"]) > 0.0
        )
    assert rows("metric", N=625, mu=0.058, width=0.0)[0]["lower"] == "602"
    assert (
        rows("restart", N=441, eps=0.005, observed_time=1 / 3)[0]["conditional"] == "40"
    )
    assert rows("directions", n=256, m=128, eps=0.07)[0]["rank_discrete"] == "9"
    assert rows("transfer", N_fine=1089, coarse_cut=0.03)
    for name in ("pocket", "hook", "slit", "shade"):
        pack = np.load(OUT / (name + ".npz"))
        V = pack["encoder"]
        assert np.max(abs(V @ V.T - np.eye(len(V)))) < 1.0e-9
    print(
        "OK: visibility, adjoint, nonlinear finite difference, stored results and encoders"
    )


if __name__ == "__main__":
    run()
