"""How much does requiring ALL points to agree cost?
Use finite physical readout widths, explicitly distinguished from process smoothing.
"""

from coupled import Process, sample
from mesh import save
from scipy.linalg import eigh
import numpy as np


def run():
    rows = []
    for mu in [0.058, 0.0]:
        for k in [8, 12, 16, 20, 24]:
            p = sample("hook", k)
            o = Process(p, mu=mu)
            _, M = o.evolve(linearize=True)
            n = p.n
            G = M @ M.T
            del M
            K = p.K.toarray() / np.sqrt(np.outer(p.mass, p.mass))
            lam, L = eigh(K)
            for ell in [0.0, 0.12, 0.24]:
                if ell:
                    H = (L * np.exp(-(ell**2) * lam / 2)) @ L.T
                    blocks = G.reshape(3, n, 3, n).transpose(0, 2, 1, 3)
                    B = (H @ blocks @ H).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
                else:
                    B = G
                l, U = eigh(B)
                l = np.maximum(l, 0)
                tail = np.sqrt(np.cumsum((U**2) * l, axis=1)) / o.Wo[:, None]
                for e in [0.03]:
                    r = int(np.sum(l > e * e))
                    lb = int(np.sum(np.cumsum(l) > e * e))
                    rp = int(np.sum(np.max(tail, axis=0) > e))
                    rows.append(
                        dict(
                            mu=mu,
                            k=k,
                            N=n,
                            width=ell,
                            eps=e,
                            rms_rank=r,
                            lower=lb,
                            sufficient=rp,
                            point_at_rms_rank=tail[:, -1 - r].max(),
                        )
                    )
            print(
                mu,
                k,
                [(a["rms_rank"], a["lower"], a["sufficient"]) for a in rows[-3:]],
                flush=True,
            )
            save("metric", rows)


if __name__ == "__main__":
    run()
