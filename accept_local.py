"""Check the local guard against tiny controls and two independent dense audits."""
from check import REF  # Sets the same single-thread environment before importing NumPy.
import sys

import numpy as np
from local_guard import decide

sys.path.insert(0, str(REF))
from auto import auto
from coupled import Process, sample
from extras import skew

TAU = 0.03


def audit(label, adjoint, Z, w, oracle, block):
    widths = []

    def bounded(B):
        if B.ndim != 2 or B.shape[0] != w.size or not 0 < B.shape[1] <= block:
            raise ValueError("Adjoint probes must be columns within the block budget")
        widths.append(B.shape[1])
        return adjoint(B)

    gains, use_reduced = decide(bounded, Z.copy(), w.copy(), TAU, block=block)
    if np.shape(gains) != w.shape or not isinstance(use_reduced, (bool, np.bool_)):
        raise ValueError("Expected one gain per output and a boolean decision")
    np.testing.assert_allclose(gains, oracle, rtol=1e-7, atol=1e-10)
    if use_reduced != bool(oracle.max() <= TAU) or not widths:
        raise ValueError("Incorrect local decision or no adjoint probes")
    print(f"{label}: peak={oracle.max():.8g}, row={oracle.argmax()}, "
          f"probes={sum(widths)}, block={max(widths)}, use_reduced={use_reduced}")
    return use_reduced


def run():
    # Positive control with nonuniform weights. The second input is partly visible.
    w = np.array([.3, .4, np.sqrt(.75)])
    A = np.array([[1., .004], [2., .006], [-1., -.009]])
    Z = np.array([[1.], [0.]])
    for scale in (1., 4.):
        audit(f"control-{scale}", lambda B: scale * (A.T @ B), Z, w,
              scale * np.abs(A[:, 1]) / w, 2)

    for label, p in [("hook", sample("hook", 12)), ("skew", skew(6))]:
        model = Process(p)
        actions, Z, _ = auto(model, eps=TAU, seed=942)
        # For this test only, compute a dense answer after acquiring the basis.
        _, M = model.evolve(linearize=True)
        residual = M - actions.forward(Z) @ Z.T
        oracle = np.linalg.norm(residual, axis=1) / model.Wo
        accepted = audit(label, actions.adjoint, Z, model.Wo, oracle, 16)
        if label == "hook" and accepted:
            raise ValueError("The hook counterexample must trigger rejection")
    print("PASS L1: discrete, linear, frozen-visibility local screening only")


if __name__ == "__main__":
    run()
