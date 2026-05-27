import argparse
import numpy as np

from .core import compute_MinEnergyTrajPlanectory
from .io import save_trajectory


def _parse_vec2(text: str) -> np.ndarray:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected two comma-separated numbers, e.g. '0,0'")
    return np.array([float(parts[0]), float(parts[1])], dtype=float)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="min-energy-traj",
        description="Minimum-energy trajectory for a 2nd-order nonlinear system (MATLAB-translated, no DIDO).",
    )

    p.add_argument("--k", type=float, default=0.05, help="drag coefficient k (default: 0.05)")
    p.add_argument("--a", type=float, default=1.0, help="scaling a in u=clip(p2/a,U) (default: 1.0)")
    p.add_argument("--V", type=float, default=20.0, help="velocity constraint upper bound V (default: 20.0)")
    p.add_argument("--U", type=float, default=10.0, help="control saturation bound U (default: 10.0)")
    p.add_argument("--X0", type=_parse_vec2, default=np.array([0.0, 0.0]), help="start state 'x1,x2' (default: 0,0)")
    p.add_argument("--Xf", type=_parse_vec2, default=np.array([20.0, 0.0]), help="goal state 'x1,x2' (default: 20,0)")
    p.add_argument("--tf", type=float, default=5.0, help="trajectory horizon tf (default: 5.0)")
    p.add_argument("--T", type=float, default=20.0, help="aux horizon T used in MATLAB script (default: 20.0)")
    p.add_argument("--dt", type=float, default=1e-4, help="small dt used in MATLAB stitching (default: 1e-4)")
    p.add_argument("--c0", type=float, default=100.0, help="initial guess constant c (default: 100.0)")

    p.add_argument("--no-plot", action="store_true", help="disable plotting")
    p.add_argument("--save", type=str, default=None, help="path to save trajectory (e.g. out/traj.npz or out/traj.csv)")
    p.add_argument("--format", choices=["npz", "csv"], default=None, help="force save format (npz/csv). If omitted, inferred from extension.")
    p.add_argument("--quiet", action="store_true", help="print minimal output")

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    plot = not args.no_plot

    res = compute_MinEnergyTrajPlanectory(
        k=args.k,
        a=args.a,
        V=args.V,
        U=args.U,
        X0=args.X0,
        Xf=args.Xf,
        tf=args.tf,
        T=args.T,
        dt=args.dt,
        c0=args.c0,
        plot=plot,
    )

    out_path = None
    if args.save:
        fmt = args.format
        if fmt is None:
            fmt = "csv" if args.save.lower().endswith(".csv") else "npz"

        out_path = save_trajectory(
            args.save,
            t=res.t,
            x1=res.x1,
            x2=res.x2,
            u=res.u,
            cost=res.cost,
            fmt=fmt,
            extra={
                "k": args.k, "a": args.a, "V": args.V, "U": args.U,
                "X0": args.X0.tolist(), "Xf": args.Xf.tolist(),
                "tf": args.tf
            },
        )

    if not args.quiet:
        print(f"cost: {res.cost:.8g}")
        print(f"samples: {len(res.t)}")
        if out_path:
            print(f"saved: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
