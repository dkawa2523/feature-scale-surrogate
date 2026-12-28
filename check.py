"""Reproduce the frozen reference. These checks do not qualify a new solver."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.pop("PYTHONOPTIMIZE", None)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"


def quick():
    """Live counterexample. Neither the basis nor the perturbation is read from disk."""
    import numpy as np

    sys.path.insert(0, str(REF))
    from auto import auto
    from coupled import Process, sample

    model = Process(sample("hook", 12))
    tau, amplitude = 0.03, 0.002
    limit = tau * amplitude
    actions, Z, log = auto(model, eps=tau, seed=942)
    F = actions.forward(Z)
    # The full Jacobian is an audit oracle for this small case only, after selection.
    _, M = model.evolve(linearize=True)
    R = M - F @ Z.T
    rms_gain = np.linalg.svd(R, compute_uv=False)[0]
    point_gains = np.linalg.norm(R, axis=1) / model.Wo
    row = int(np.argmax(point_gains))
    v = R[row] / np.linalg.norm(R[row])
    step, node = divmod(row, model.n)
    print(f"rank={Z.shape[1]} RMS_bound={log[-1][1]:.8f} RMS_gain={rms_gain:.8f} "
          f"point_gain={point_gains[row]:.8f} time={step + 1}/3 node={node}")
    if not rms_gain <= log[-1][1] <= tau < point_gains[row]:
        raise ValueError("Expected a valid RMS bound but an unsafe local gain")
    for sign in (-1, 1):
        dx = sign * amplitude * v
        d = dx.reshape(model.Wi.shape) / model.Wi
        m, b, c = .15 + d[:, :model.D], .08 + d[:, model.D], d[:, model.D+1:]
        incoming = min((model.source(j, "base") + c).min() for j in range(model.steps))
        if min(m.min(), b.min(), incoming) < 0 or max(m.max(), b.max()) > 1:
            raise ValueError("Initial perturbation outside test domain")
        pred = actions.y + F @ (Z.T @ dx)
        err = model.evolve(d) - pred
        rms = np.linalg.norm(err)
        local = np.max(np.abs(err / model.Wo))
        print(f"sign={sign:+d} RMS={rms:.8g} peak={local:.8g} limit={limit:.8g} "
              f"peak/limit={local/limit:.2f}")
        if not (model.min_E > 0 and rms <= limit < local):
            raise ValueError("Expected RMS pass and local failure for each sign")
    print("PASS: counterexample reproduced. Reduced prediction must be rejected locally.")


def compare_csv(ref, actual):
    # Timings and timing-derived fields are machine-dependent.
    skip = {"seconds", "prep_s", "solve_s", "project_s", "ratio", "breakeven"}
    with ref.open(newline="") as a, actual.open(newline="") as b:
        left, right = csv.DictReader(a), csv.DictReader(b)
        if left.fieldnames != right.fieldnames:
            raise ValueError(f"Changed columns in {ref.name}")
        for i, (x, y) in enumerate(zip(left, right, strict=True), 2):
            for key in x.keys() - skip:
                if x[key] == y[key]:
                    continue
                try:
                    if math.isclose(float(x[key]), float(y[key]), rel_tol=1e-5, abs_tol=1e-8):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{ref.name}:{i} {key}: expected {x[key]}, got {y[key]}")


def full():
    # No reference outputs in the fresh run. Keep failures available for inspection.
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    trial = Path(tempfile.mkdtemp(prefix="replay-", dir=out))
    print(f"Fresh run under {trial}", flush=True)
    for script in [*REF.glob("*.py"), REF / "run.sh"]:
        shutil.copyfile(script, trial / script.name)
    subprocess.run(["bash", "run.sh"], cwd=trial, check=True)
    names = {f.name for f in (REF / "out").glob("*.csv")}
    if len(names) != 17 or names != {f.name for f in (trial / "out").glob("*.csv")}:
        raise ValueError("Expected all 17 CSV outputs")
    for name in sorted(names):
        compare_csv(REF / "out" / name, trial / "out" / name)
    print("PASS: 17 reference CSVs reproduced (excluding timings).")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", nargs="?", choices=["quick", "full"], default="quick")
    if sys.flags.optimize:
        cli.error("Use a non-optimized Python interpreter to retain assertions")
    if cli.parse_args().mode == "full":
        full()
    else:
        subprocess.run([sys.executable, str(REF / "verify.py")], check=True)
    quick()
