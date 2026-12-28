"""Separate exact spectral tests. Plate gap zero labels the vertical identity limit."""

import numpy as np
from scipy.special import k1
from scipy.linalg import svdvals
from mesh import save


def run():
    rows = []
    for n in [8, 16, 32, 64, 128, 256, 512]:
        f = np.fft.fftfreq(n) * n
        for g in [0.1, 0.04, 0.015, 0.0, 2 / n]:
            z = 2 * np.pi * g * np.hypot(f[:, None], f)
            b = np.ones_like(z)
            i = z != 0
            b[i] = z[i] * k1(z[i])
            for rho in [0.0, 0.8]:
                gain = (1 - rho) * b / (1 - rho * b)
                for eps in [0.07, 0.03]:
                    rows.append(
                        dict(
                            N=n,
                            nxy=n * n,
                            gap=g,
                            law="closing"
                            if g == 2 / n
                            else "fixed"
                            if g
                            else "vertical",
                            rho=rho,
                            eps=eps,
                            rank=int((gain > eps).sum()),
                        )
                    )
    save("plates", rows)
    rows = []
    for n in [8, 16, 32, 64, 128, 256, 512, 1024]:
        s = svdvals((np.tril(np.ones((n, n)), -1) + 0.5 * np.eye(n)) / n)
        for eps in [0.01, 0.03]:
            rows.append(
                dict(
                    n=n,
                    eps=eps,
                    rank=int((s > eps).sum()),
                    limit=int(np.floor(0.5 + 1 / (np.pi * eps))),
                    s1=s[0],
                    identity=n,
                )
            )
    save("depth", rows)


if __name__ == "__main__":
    run()
