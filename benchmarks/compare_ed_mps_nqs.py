"""Compare ED, MPS and NQS on the feedback reservoir (issue: QRC-NQS calibration).

Three cases on the open Ising chain
``H_fb = -J sum Z_i Z_{i+1} - h_x sum X_i - h_fb sum <Z_i>_{k-1} Z_i``
(default: ``a_in = 0.1``, ``dt = 1``, ``h_fb = 1``, ``J = h_x = 1``):

1. ``trajectory``: the three engines driven by the same inputs. Writes
   ``MSE_Z(k) = mean_i (<Z_i>_engine - <Z_i>_ED)^2`` along the trajectory and
   the memory curve ``R^2(tau)`` with ``C_STM = sum_tau R^2(tau)`` for every
   engine whose run is long enough.
2. ``samples``: one cycle from random feedbacks, NQS with Metropolis sampling
   (``n_samples`` in ``--samples``) against ED; error on ``<Z_i>``.
3. ``scaling``: wall time of one cycle against ``N`` for each engine.

Every run writes ``outputs/compare_ed_mps_nqs/<case>/results.npz`` and a
figure next to it. Examples::

    uv run python benchmarks/compare_ed_mps_nqs.py trajectory --n 8 --steps 1300 \
        --nqs-steps 60
    uv run python benchmarks/compare_ed_mps_nqs.py samples --n 8 --samples 1000 10000
    uv run python benchmarks/compare_ed_mps_nqs.py scaling --sizes 8 12 16 24 \
        --ed-max 12 --nqs-max 8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from QELM.NQS.qelm.feedback import FeedbackReservoir, encoding_angle, memory_capacity
from QELM.NQS.qelm.feedback_engines import (
    EDEngine,
    MPSEngine,
    NQSEngine,
    run_engine,
)

COLORS = {"ED": "#222222", "MPS": "#1f77b4", "NQS": "#d62728"}


def _out(case: str, label: str = "") -> Path:
    name = f"{case}_{label}" if label else case
    path = Path(__file__).resolve().parents[1] / "outputs" / "compare_ed_mps_nqs" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _reservoir(args: argparse.Namespace, n: int) -> FeedbackReservoir:
    return FeedbackReservoir(
        n_spins=n, a_in=args.a_in, dt=args.dt, hfb=args.hfb, J=args.J, hx=args.hx
    )


def _progress(name: str):  # type: ignore[no-untyped-def]
    start = time.perf_counter()

    def report(k: int, total: int) -> None:
        if (k + 1) % max(1, total // 10) == 0 or k + 1 == total:
            elapsed = time.perf_counter() - start
            print(f"  {name}: {k + 1}/{total} cycles, {elapsed:.0f} s", flush=True)

    return report


def trajectory(args: argparse.Namespace) -> None:
    reservoir = _reservoir(args, args.n)
    xs = np.random.default_rng(args.seed).uniform(0, 1, args.steps)
    engines = {
        "ED": (EDEngine(reservoir), args.steps),
        "MPS": (
            MPSEngine(reservoir),
            args.steps if args.mps_steps is None else args.mps_steps,
        ),
        "NQS": (
            NQSEngine(
                reservoir,
                alpha=args.alpha,
                n_samples=args.nqs_samples,
                diag_shift=args.nqs_shift,
            ),
            args.nqs_steps,
        ),
    }
    runs = {}
    for name, (engine, steps) in engines.items():
        if steps <= 0:
            continue
        print(f"{name}: {steps} cycles", flush=True)
        runs[name] = run_engine(engine, xs[:steps], progress=_progress(name))
    n = args.n
    ref = runs["ED"].features
    mse = {
        name: np.mean((run.features[:, :n] - ref[: len(run.features), :n]) ** 2, 1)
        for name, run in runs.items()
        if name != "ED"
    }
    memory = {}
    for name, run in runs.items():
        if len(run.features) > args.washout + args.train + 50:
            memory[name] = memory_capacity(
                run.features,
                xs[: len(run.features)],
                washout=args.washout,
                n_train=args.train,
                max_delay=args.max_delay,
            )
    out = _out("trajectory", args.label)
    np.savez(
        out / "results.npz",
        inputs=xs,
        **{f"features_{k}": v.features for k, v in runs.items()},
        **{f"wall_{k}": v.wall_times for k, v in runs.items()},
        **{f"mse_{k}": v for k, v in mse.items()},
        **{f"memory_{k}": v for k, v in memory.items()},
    )
    for name, run in runs.items():
        cap = f", C_STM = {memory[name].sum():.3f}" if name in memory else ""
        extra = f", max MSE_Z = {mse[name].max():.2e}" if name in mse else ""
        print(
            f"{name}: {np.median(run.wall_times):.3f} s per cycle (median){extra}{cap}"
        )

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    shown = min(len(runs["NQS"].features) if "NQS" in runs else 60, 60)
    ax = axes[0]
    for name, run in runs.items():
        ax.plot(run.features[:shown, 0], label=name, color=COLORS[name], lw=1.2)
    ax.set_xlabel("cycle k")
    ax.set_ylabel(r"$\langle Z_0 \rangle_k$")
    ax.legend(frameon=False)
    ax = axes[1]
    for name, values in mse.items():
        ax.semilogy(np.maximum(values, 1e-18), label=name, color=COLORS[name])
    ax.set_xlabel("cycle k")
    ax.set_ylabel(r"MSE$_Z$ against ED")
    ax.legend(frameon=False)
    ax = axes[2]
    for name, r2 in memory.items():
        delays = np.arange(1, r2.size + 1)
        ax.plot(
            delays,
            r2,
            "o-",
            ms=3,
            color=COLORS[name],
            label=f"{name}, C = {r2.sum():.2f}",
        )
    ax.set_xlabel(r"delay $\tau$")
    ax.set_ylabel(r"$R^2(\tau)$")
    if memory:
        ax.legend(frameon=False)
    else:
        need = args.washout + args.train + 50
        ax.text(
            0.5,
            0.5,
            f"C_STM needs > {need} cycles",
            ha="center",
            transform=ax.transAxes,
        )
    fig.suptitle(f"N = {args.n}, a_in = {args.a_in}, dt = {args.dt}, h_fb = {args.hfb}")
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=150)
    print(f"wrote {out}")


def samples(args: argparse.Namespace) -> None:
    reservoir = _reservoir(args, args.n)
    rng = np.random.default_rng(args.seed)
    cases = [
        (
            float(encoding_angle(rng.uniform(), a_in=args.a_in)),
            rng.uniform(-1, 1, args.n),
        )
        for _ in range(args.cycles)
    ]
    ed = EDEngine(reservoir)
    refs = np.array([ed.cycle(theta, z) for theta, z in cases])
    exact = NQSEngine(reservoir, alpha=args.alpha, diag_shift=args.nqs_shift)
    variational = np.array([exact.cycle(theta, z) for theta, z in cases])
    rows = {"full_sum": variational}
    walls = {}
    for ns in args.samples:
        engine = NQSEngine(
            reservoir, alpha=args.alpha, n_samples=ns, diag_shift=args.mc_shift
        )
        values, times = [], []
        for theta, z in cases:
            start = time.perf_counter()
            values.append(engine.cycle(theta, z))
            times.append(time.perf_counter() - start)
        rows[str(ns)] = np.array(values)
        walls[str(ns)] = np.array(times)
        print(f"n_samples = {ns}: {np.median(times):.1f} s per cycle", flush=True)
    n = args.n
    mse = {k: np.mean((v[:, :n] - refs[:, :n]) ** 2, axis=1) for k, v in rows.items()}
    for k, v in mse.items():
        print(f"{k}: MSE_Z median {np.median(v):.2e}, max {v.max():.2e}")
    out = _out("samples", args.label)
    np.savez(
        out / "results.npz",
        ed=refs,
        **{f"nqs_{k}": v for k, v in rows.items()},
        **{f"mse_{k}": v for k, v in mse.items()},
        **{f"wall_{k}": v for k, v in walls.items()},
    )
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    ns = np.array(args.samples, dtype=float)
    med = [np.median(mse[str(s)]) for s in args.samples]
    ax.loglog(ns, med, "o-", color=COLORS["NQS"], label="NQS Monte Carlo")
    ax.loglog(ns, med[0] * ns[0] / ns, "--", color="gray", label=r"$\propto 1/N_s$")
    ax.axhline(np.median(mse["full_sum"]), color="k", ls=":", label="NQS full sum")
    ax.set_xlabel(r"$N_{\mathrm{samples}}$")
    ax.set_ylabel(r"median MSE$_Z$ after one cycle")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "samples.png", dpi=150)
    print(f"wrote {out}")


def scaling(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    rows: dict[str, list[tuple[int, float]]] = {"ED": [], "MPS": [], "NQS": []}
    for n in args.sizes:
        reservoir = _reservoir(args, n)
        engines = {"MPS": MPSEngine(reservoir)}
        if n <= args.ed_max:
            engines["ED"] = EDEngine(reservoir)
        if n <= args.nqs_max:
            engines["NQS"] = NQSEngine(
                reservoir, alpha=args.alpha, n_samples=args.nqs_samples
            )
        for name, engine in engines.items():
            times = []
            for rep in range(args.repeats + 1):
                theta = float(encoding_angle(rng.uniform(), a_in=args.a_in))
                start = time.perf_counter()
                engine.cycle(theta, rng.uniform(-1, 1, n))
                if rep > 0:  # the first call includes compilation
                    times.append(time.perf_counter() - start)
            rows[name].append((n, float(np.median(times))))
            print(f"N = {n}, {name}: {np.median(times):.3f} s per cycle", flush=True)
    out = _out("scaling", args.label)
    np.savez(out / "results.npz", **{k: np.array(v) for k, v in rows.items() if v})
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    for name, values in rows.items():
        if values:
            arr = np.array(values)
            ax.semilogy(arr[:, 0], arr[:, 1], "o-", color=COLORS[name], label=name)
    ax.set_xlabel("N")
    ax.set_ylabel("wall time per cycle (s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "scaling.png", dpi=150)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="case", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--a-in", type=float, default=0.1)
    common.add_argument("--dt", type=float, default=1.0)
    common.add_argument("--hfb", type=float, default=1.0)
    common.add_argument("--J", type=float, default=1.0)
    common.add_argument("--hx", type=float, default=1.0)
    common.add_argument("--alpha", type=int, default=4)
    common.add_argument("--nqs-shift", type=float, default=1e-5)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--label", default="", help="suffix of the output folder")
    p = sub.add_parser("trajectory", parents=[common])
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--steps", type=int, default=1300)
    p.add_argument("--nqs-steps", type=int, default=60)
    p.add_argument("--mps-steps", type=int, default=None, help="default: --steps")
    p.add_argument("--nqs-samples", type=int, default=None)
    p.add_argument("--washout", type=int, default=200)
    p.add_argument("--train", type=int, default=700)
    p.add_argument("--max-delay", type=int, default=20)
    p = sub.add_parser("samples", parents=[common])
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--samples", type=int, nargs="+", default=[1000, 10000])
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--mc-shift", type=float, default=1e-4)
    p = sub.add_parser("scaling", parents=[common])
    p.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24])
    p.add_argument("--ed-max", type=int, default=12)
    p.add_argument("--nqs-max", type=int, default=8)
    p.add_argument("--nqs-samples", type=int, default=None)
    p.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    {"trajectory": trajectory, "samples": samples, "scaling": scaling}[args.case](args)


if __name__ == "__main__":
    main()
