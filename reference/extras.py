"""Irregular surfaces and time refinement without a fixed observation count."""

from mesh import Mesh, OUT, save
from coupled import Process, sample, spectrum
from scipy.spatial import Delaunay
import numpy as np


def skew(k):
    # L-shaped footprint with a cutout. The triangulation is NOT a tensor grid.
    v = np.linspace(-1, 1, k + 1)
    pts = np.stack(np.meshgrid(v, v), -1).reshape(-1, 2)
    rng = np.random.default_rng(100 + k)
    pts += (
        rng.uniform(-0.46, 0.46, pts.shape) / k * (abs(pts) < 1) * (abs(pts) > 1.0e-10)
    )
    pts = pts[(pts.min(1) <= 0)]
    faces = Delaunay(pts).simplices
    faces = faces[pts[faces].mean(1).min(1) < 0]
    u, v = pts.T
    x = np.column_stack([u + 0.11 * v, v, 0.2 * u * u + 0.24 * v * v + 0.22 * u * v])
    return Mesh(x, faces)


def run():
    rows = []
    for case in ["all_steps", "skew"]:
        for i in [3, 6, 12, 18, 24] if case == "all_steps" else [6, 10, 14, 18]:
            p = skew(i) if case == "skew" else sample("hook", 6)
            if case == "skew":
                obj = Process(p)
                flag = False
            else:
                obj = Process(p, i, i, steps=i)
                flag = True
            y, M = obj.evolve(linearize=True, all_times=flag)
            s, U = spectrum(M)
            rows.append(
                dict(
                    case=case,
                    k=i,
                    n=p.n,
                    tri=len(p.F),
                    mask_zero=int(np.sum(~p.vis) // 2),
                    steps=obj.steps,
                    observations=len(y) // p.n,
                    D=obj.D,
                    A=obj.A,
                    inputs=M.shape[1],
                    outputs=M.shape[0],
                    r01=int(sum(s > 0.01)),
                    r02=int(sum(s > 0.02)),
                    r03=int(sum(s > 0.03)),
                    s1=s[0],
                )
            )
            if case == "skew" and i == 14:
                np.savez_compressed(
                    OUT / "skew_mesh.npz", x=p.x, f=p.F, h=(y / obj.Wo).reshape(3, -1)
                )
            print(case, i, rows[-1], flush=True)
            save("extras", rows)


if __name__ == "__main__":
    run()
