#!/usr/bin/env python3
"""Count oxygen atoms in 0 <= z < 105 Å and calculate shear stress.

Python translation of ``calc_avg_oxygen_0_105.m``.

The script streams ``water_flow.xyz`` from the same directory as this file,
so it can process large trajectories without loading the whole XYZ file into
memory. Only frames in the final 100 ps are used when all frame headers contain
``Time=...`` in femtoseconds.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np


# Analysis parameters copied from the MATLAB script.
Z_MIN_A = 0.0
Z_MAX_A = 105.0
TARGET_SPECIES = "O"
STEADY_WINDOW_PS = 100.0
FORCE_PER_OXYGEN_EV_PER_A = 0.0005
TOTAL_WALL_AREA_A2 = 3864.0
EV_PER_A3_TO_MPA = 160217.66208

_TIME_PATTERN = re.compile(
    r"Time=([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)"
)


def parse_frame_time_fs(header: str) -> float:
    """Return the frame time in fs, or NaN when ``Time=`` is absent."""
    match = _TIME_PATTERN.search(header)
    return float(match.group(1)) if match else math.nan


def read_oxygen_counts(
    xyz_file: Path,
    z_min_a: float = Z_MIN_A,
    z_max_a: float = Z_MAX_A,
    target_species: str = TARGET_SPECIES,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream an XYZ trajectory and return per-frame counts and times in fs."""
    frame_counts: list[int] = []
    frame_times_fs: list[float] = []

    try:
        handle = xyz_file.open("r", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise FileNotFoundError(f"Cannot open {xyz_file}") from exc

    with handle:
        while True:
            atom_count_line = handle.readline()
            if atom_count_line == "":
                break

            atom_count_line = atom_count_line.strip()
            if not atom_count_line:
                continue

            frame_number = len(frame_counts) + 1
            try:
                number_of_atoms_float = float(atom_count_line)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid atom count at frame {frame_number}: "
                    f"{atom_count_line}"
                ) from exc

            if (
                not math.isfinite(number_of_atoms_float)
                or number_of_atoms_float <= 0
                or not number_of_atoms_float.is_integer()
            ):
                raise ValueError(
                    f"Invalid atom count at frame {frame_number}: "
                    f"{atom_count_line}"
                )
            number_of_atoms = int(number_of_atoms_float)

            header = handle.readline()
            if header == "":
                warnings.warn(
                    f"Ignoring incomplete trailing frame {frame_number}: "
                    "missing header.",
                    RuntimeWarning,
                )
                break

            count_in_region = 0
            complete_frame = True

            for atom_i in range(1, number_of_atoms + 1):
                line = handle.readline()
                if line == "":
                    warnings.warn(
                        f"Ignoring incomplete trailing frame {frame_number}: "
                        f"missing atom line {atom_i} of {number_of_atoms}.",
                        RuntimeWarning,
                    )
                    complete_frame = False
                    break

                parts = line.split()
                if not parts or parts[0] != target_species:
                    continue

                # Expected columns: species x y z [...].
                if len(parts) >= 4:
                    try:
                        z_a = float(parts[3])
                    except ValueError:
                        continue
                    if z_min_a <= z_a < z_max_a:
                        count_in_region += 1

            if not complete_frame:
                break

            frame_counts.append(count_in_region)
            frame_times_fs.append(parse_frame_time_fs(header))

    return (
        np.asarray(frame_counts, dtype=float),
        np.asarray(frame_times_fs, dtype=float),
    )


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    xyz_file = script_dir / "water_flow.xyz"

    frame_counts, frame_times_fs = read_oxygen_counts(xyz_file)
    frame_times_ps = frame_times_fs * 1.0e-3

    if frame_counts.size == 0:
        raise RuntimeError(f"No frames were found in {xyz_file}")

    if np.all(np.isfinite(frame_times_ps)):
        steady_end_ps = float(frame_times_ps[-1])
        steady_start_ps = steady_end_ps - STEADY_WINDOW_PS
        steady_indices = (
            (frame_times_ps >= steady_start_ps)
            & (frame_times_ps <= steady_end_ps)
        )
    else:
        warnings.warn(
            "Frame times could not be read from all headers. Using all "
            "frames because the final 100 ps cannot be identified.",
            RuntimeWarning,
        )
        steady_indices = np.ones(frame_counts.shape, dtype=bool)

    steady_frame_counts = frame_counts[steady_indices]
    if steady_frame_counts.size == 0:
        raise RuntimeError(
            f"No frames found in the final {STEADY_WINDOW_PS:.12g} ps window."
        )

    average_count = float(np.mean(steady_frame_counts))
    friction_shear_stress_ev_per_a3 = (
        FORCE_PER_OXYGEN_EV_PER_A * average_count / TOTAL_WALL_AREA_A2
    )
    friction_shear_stress_mpa = (
        friction_shear_stress_ev_per_a3 * EV_PER_A3_TO_MPA
    )

    print(f"Steady average O count: {average_count:.12g}")
    print(f"Friction shear stress: {friction_shear_stress_mpa:.12g} MPa")


if __name__ == "__main__":
    main()
