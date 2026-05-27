import numpy as np
import csv
from pathlib import Path
from typing import Literal, Optional, Dict, Any

def save_trajectory(
    path: str,
    *,
    t: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    u: np.ndarray,
    cost: float,
    fmt: Literal["npz", "csv"] = "npz",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Save trajectory to disk.

    - fmt="npz": saves a compressed NumPy archive with arrays and metadata.
    - fmt="csv": saves a CSV file with columns: t,x1,x2,u and a small header comment for cost.

    Returns the resolved output path as a string.
    """
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    t = np.asarray(t)
    x1 = np.asarray(x1)
    x2 = np.asarray(x2)
    u = np.asarray(u)

    if fmt == "npz":
        meta = {"cost": float(cost)}
        if extra:
            for k, v in extra.items():
                try:
                    meta[k] = float(v) if isinstance(v, (int, float, np.number)) else v
                except Exception:
                    meta[k] = str(v)

        np.savez_compressed(
            p, t=t, x1=x1, x2=x2, u=u,
            **{f"meta_{k}": v for k, v in meta.items()}
        )

    elif fmt == "csv":
        with p.open("w", newline="", encoding="utf-8") as fp:
            fp.write(f"# cost={float(cost)}\n")
            writer = csv.writer(fp)
            writer.writerow(["t", "x1", "x2", "u"])
            for ti, xi1, xi2, ui in zip(t, x1, x2, u):
                writer.writerow([float(ti), float(xi1), float(xi2), float(ui)])
    else:
        raise ValueError(f"Unsupported fmt: {fmt}")

    return str(p)
