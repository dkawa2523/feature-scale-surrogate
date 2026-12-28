"""Angular quadrature, aliasing and space-angle correlations in a two-plane test."""

import numpy as np
from mesh import save


def run():
    rows = []
    rho = 0.8
    for n in [16, 32, 64, 128, 256, 512]:
        k = np.fft.fftfreq(n) * n
        # Continuous uniform shift box [-1/4,1/4]^2. Unit torus.
        truth = np.outer(np.sinc(k * 0.5), np.sinc(k * 0.5))

        def gain(b):
            return (1 - rho) * b / (1 - rho * b)

        for m in [4, 8, 16, 32, 64, 128, 256, 512]:
            offsets = ((np.arange(m) + 0.5) / m - 0.5) * 0.5
            q = np.cos(2 * np.pi * k[:, None] * offsets).mean(1)
            b = np.outer(q, q)
            for eps in [0.07, 0.03]:
                rows.append(
                    dict(
                        n=n,
                        m=m,
                        angles=m * m,
                        eps=eps,
                        rank_continuous=int((abs(gain(truth)) > eps).sum()),
                        rank_discrete=int((abs(gain(b)) > eps).sum()),
                        uniform_operator_error=np.max(abs(gain(b) - gain(truth))),
                        independent_angular_rank=int(
                            (((1 - rho) / (1 - rho * b)) > eps).sum()
                        ),
                        shared_angle_lower=int(min(n // 2, m) ** 2),
                    )
                )
    save("directions", rows)


if __name__ == "__main__":
    run()
