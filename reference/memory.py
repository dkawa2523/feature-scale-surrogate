"""Conditional memory remaining at a restart. Geometry is supplied noiselessly and at no cost.
The inlet is known (no spectral uncertainty), initial material and cover may vary.
"""

from mesh import save
from coupled import Process, sample, spectrum
import numpy as np


def run():
    rows = []
    for k in (4, 6, 8, 10, 12, 16, 20):
        o = Process(sample("hook", k))
        y, M = o.evolve(linearize=True)
        n = o.n
        J = M.reshape(3 * n, n, -1)[:, :, : o.D + 1].reshape(3 * n, -1)
        for index in (1, 2):
            H = np.sqrt(3) * J[(index - 1) * n : index * n]
            F = np.sqrt(3 / (3 - index)) * J[index * n :]
            s, U = spectrum(H)
            assert s[-1] > 1.0e-10
            V = (U.T @ H) / s[:, None]
            R = F - (F @ V.T) @ V
            sf, _ = spectrum(F)
            res, _ = spectrum(R)
            for eps in (0.03, 0.01, 0.005, 0.002):
                rows.append(
                    dict(
                        k=k,
                        N=n,
                        observed_time=index / 3,
                        eps=eps,
                        unconditional=int(sum(sf > eps)),
                        conditional=int(sum(res > eps)),
                        largest_omitted_without_states=res[0],
                        min_observed=s[-1],
                        condition=s[0] / s[-1],
                    )
                )
        save("restart", rows)


if __name__ == "__main__":
    run()
