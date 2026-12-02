#!/usr/bin/env python3
# MATH-H410 Monte Carlo project (ULB, 2026)
# Author: C. Muller, December 2026

import math
from pathlib import Path
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

F64: TypeAlias = npt.NDArray[np.float64]

ROOT: Path = Path(__file__).resolve().parent.parent
EMIN: float = 1.0e-5
EMAX: float = 2.0e7
PPD: int = 8000  # Points per decade (resolves the 56Fe keV-MeV resonances)

REACTIONS: list[tuple[str, int, str]] = [
    ("H_1", 2, "scat"),
    ("H_1", 102, "abs"),
    ("C_6", 2, "scat"),
    ("B_5", 2, "scat"),
    ("B_5", 107, "abs"),
    ("Cd_113", 2, "scat"),
    ("Cd_113", 102, "abs"),
    ("Fe_26", 2, "scat"),
    ("Fe_26", 102, "abs"),
    ("Au_79", 2, "scat"),
    ("Au_79", 102, "abs"),
]


def load(path: Path) -> tuple[F64, F64]:
    energies: list[float] = []
    sigmas: list[float] = []
    with path.open(encoding="utf-8-sig") as fh:
        for line in fh:
            parts = line.split(";")
            if len(parts) != 2:
                continue
            try:
                e = float(parts[0])
                s = float(parts[1])
            except ValueError:
                continue
            energies.append(e)
            sigmas.append(s)
    return np.array(energies, dtype=np.float64), np.array(sigmas, dtype=np.float64)


def main() -> None:
    n_pts = round(PPD * math.log10(EMAX / EMIN)) + 1
    grid: F64 = np.logspace(math.log10(EMIN), math.log10(EMAX), n_pts, dtype=np.float64)

    cols: list[F64] = [grid]
    headers: list[str] = ["E_eV"]
    for name, mt, role in REACTIONS:
        e_nat, s_nat = load(ROOT / "DATA" / "raw" / f"{name}_MT_{mt}.csv")
        resampled: F64 = np.interp(grid, e_nat, s_nat)
        cols.append(resampled)
        headers.append(f"{name}_MT{mt}_{role}")

    data: F64 = np.column_stack(cols)
    out = ROOT / "DATA" / "xs_grid.csv"
    np.savetxt(
        out,
        data,
        delimiter=",",
        header=",".join(headers),
        comments="",
        fmt="%.7e",
    )
    print(f"{out}  ({len(grid)} x {len(headers)})")


if __name__ == "__main__":
    main()
