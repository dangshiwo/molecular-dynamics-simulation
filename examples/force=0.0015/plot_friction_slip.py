#!/usr/bin/env python3
"""Channel-average velocity and friction-slip analysis for GPUMD water flow.

Python translation of ``plot_friction_slip.m``. The script reads these files
from the same directory as itself:

- ``run.in``
- ``model.xyz``
- ``water_flow.xyz``

Slip length is calculated from::

    tau = tau0 * asinh(vs / v0)
    lambda = tau / vs
    ls = mu / lambda

The channel-average flow velocity uses water atoms in 4.2 <= y <= 20.8 Å.
Trajectory velocities are expected in Å/fs.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import savemat


# Analysis parameters copied from the MATLAB script.
BIN_WIDTH_A = 1.0
CHANNEL_Y_MIN_A = 4.2
CHANNEL_Y_MAX_A = 20.8
SMOOTH_WINDOW_FRAMES = 100
STEADY_TAIL_FRACTION = 0.10
STEADY_TOLERANCE_FRACTION = 0.02
STEADY_REQUIRED_FRACTION = 0.95
MINIMUM_STEADY_FRACTION = 0.10
FALLBACK_DISCARD_TIME_PS = 100.0

# Friction-slip parameters for the unstrained reference state.
TAU0_PA = 0.688e6
V0_M_PER_S = 46.5
MU_PA_S = 0.000855

_TIME_PATTERN = re.compile(
    r"Time=([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)"
)
_LATTICE_PATTERN = re.compile(r'Lattice="([^"]+)"')


@dataclass
class RunInfo:
    time_step_fs: float = math.nan
    dump_interval_steps: float = math.nan
    production_run_steps: float = math.nan
    expected_frames: float = math.nan
    force_element: str = ""
    force_region_min_A: float = math.nan
    force_region_max_A: float = math.nan
    force_eV_per_A: float = math.nan


@dataclass
class RawData:
    time_ps: np.ndarray
    header_time_ps: np.ndarray
    vz_water_A_per_fs: np.ndarray
    vz_oxygen_A_per_fs: np.ndarray
    oxygen_count_z_region_by_frame: np.ndarray
    avg_oxygen_count_z_region_all: float
    z_region_min_A: float
    z_region_max_A: float
    temperature_K: np.ndarray
    y_center_A: np.ndarray
    bin_width_A: float
    bin_water_mass_by_frame: np.ndarray
    bin_water_mvz_by_frame: np.ndarray
    bin_oxygen_count_by_frame: np.ndarray
    bin_oxygen_vz_sum_by_frame: np.ndarray
    frames_read: int
    frame_interval_ps: float
    frame_interval_fs: float


@dataclass
class SteadyDetection:
    vz_smooth_A_per_fs: np.ndarray
    vz_smooth_m_per_s: np.ndarray
    smooth_window_used: int
    tail_fraction: float
    tail_frames: int
    tail_start_frame: int  # MATLAB-style 1-based frame number.
    tolerance_fraction: float
    required_fraction: float
    minimum_steady_fraction: float
    v_ref_m_per_s: float
    band_low_m_per_s: float
    band_high_m_per_s: float
    steady_start_frame: int  # MATLAB-style 1-based frame number.
    discard_equil_frames: int
    discard_equil_time_ps: float
    band_fraction_after_start: float
    steady_detection_failed: bool
    fallback_discard_time_ps: float


@dataclass
class SteadyResult:
    steady_start_frame: int  # MATLAB-style 1-based frame number.
    steady_frames: int
    steady_time_ps: float
    average_temperature_K: float
    avg_oxygen_count_z_region_all: float
    avg_oxygen_count_z_region_steady: float
    vz_profile_water_A_per_fs: np.ndarray
    vz_profile_oxygen_A_per_fs: np.ndarray
    avg_water_molecules_per_bin: np.ndarray
    vs_A_per_fs: float
    vs_m_per_s: float
    vs_oxygen_A_per_fs: float
    vs_oxygen_m_per_s: float
    tau0_Pa: float
    v0_m_per_s: float
    mu_Pa_s: float
    tau_Pa: float
    tau_MPa: float
    lambda_Pa_s_per_m: float
    slip_length_m: float
    slip_length_nm: float
    slip_length_A: float


def strip_inline_comment(line: str) -> str:
    """Remove a GPUMD ``#`` comment and surrounding whitespace."""
    return line.split("#", 1)[0].strip()


def safe_float(text: str) -> float:
    """Match MATLAB ``str2double`` behavior by returning NaN on failure."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def matlab_round_positive(value: float) -> int:
    """Round a nonnegative value as MATLAB does (half away from zero)."""
    return int(math.floor(value + 0.5))


def mean_valid(values: np.ndarray) -> float:
    """Mean of finite values; return NaN when no finite values exist."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if finite.size else math.nan


def read_run_info(run_file: Path, target_dump_file: str) -> RunInfo:
    """Read GPUMD timing, dump, and external-force settings from ``run.in``."""
    info = RunInfo()
    seen_target_dump = False
    last_run_steps = math.nan

    try:
        handle = run_file.open("r", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise FileNotFoundError(f"Cannot open {run_file}.") from exc

    with handle:
        for raw_line in handle:
            line = strip_inline_comment(raw_line)
            if not line:
                continue

            parts = line.split()
            keyword = parts[0].lower()

            if keyword == "time_step" and len(parts) >= 2:
                info.time_step_fs = safe_float(parts[1])
            elif keyword == "add_z_region_force" and len(parts) >= 5:
                info.force_element = parts[1]
                info.force_region_min_A = safe_float(parts[2])
                info.force_region_max_A = safe_float(parts[3])
                info.force_eV_per_A = safe_float(parts[4])
            elif keyword == "dump_xyz" and len(parts) >= 5:
                if parts[4].lower() == target_dump_file.lower():
                    info.dump_interval_steps = safe_float(parts[3])
                    seen_target_dump = True
            elif keyword == "run" and len(parts) >= 2:
                last_run_steps = safe_float(parts[1])
                if seen_target_dump and not math.isfinite(info.production_run_steps):
                    info.production_run_steps = last_run_steps

    if not math.isfinite(info.production_run_steps):
        info.production_run_steps = last_run_steps

    if (
        math.isfinite(info.production_run_steps)
        and math.isfinite(info.dump_interval_steps)
        and info.dump_interval_steps > 0
    ):
        info.expected_frames = math.floor(
            info.production_run_steps / info.dump_interval_steps
        )

    return info


def read_wall_positions_y(model_file: Path) -> tuple[float, float]:
    """Return minimum and maximum carbon y positions from ``model.xyz``.

    This helper mirrors the MATLAB function even though the main workflow uses
    the explicitly configured channel range.
    """
    try:
        handle = model_file.open("r", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise FileNotFoundError(f"Cannot open {model_file}.") from exc

    with handle:
        first_line = handle.readline()
        handle.readline()  # Header.
        n_atoms_float = safe_float(first_line.strip())
        if not math.isfinite(n_atoms_float) or n_atoms_float <= 0:
            raise ValueError(f"Bad atom-count line in {model_file}.")
        n_atoms = int(n_atoms_float)

        carbon_y: list[float] = []
        for _ in range(n_atoms):
            atom_line = handle.readline()
            if atom_line == "":
                break
            parts = atom_line.split()
            if len(parts) >= 4 and parts[0] == "C":
                y_value = safe_float(parts[2])
                if math.isfinite(y_value):
                    carbon_y.append(y_value)

    if not carbon_y:
        raise ValueError(f"No carbon atoms were found in {model_file}.")
    return min(carbon_y), max(carbon_y)


def build_bin_edges(y_min_a: float, y_max_a: float, bin_width_a: float) -> np.ndarray:
    """Reproduce MATLAB ``y_min:width:y_max`` plus a final upper edge."""
    if bin_width_a <= 0 or y_max_a <= y_min_a:
        raise ValueError("Invalid channel limits or bin width.")

    n_full_steps = int(math.floor((y_max_a - y_min_a) / bin_width_a))
    edges = y_min_a + np.arange(n_full_steps + 1, dtype=float) * bin_width_a
    tolerance = np.finfo(float).eps * max(1.0, abs(y_max_a)) * 8.0
    if edges[-1] < y_max_a - tolerance:
        edges = np.append(edges, y_max_a)
    else:
        edges[-1] = y_max_a
    return edges


def read_header_time_ps(header: str) -> float:
    """Read ``Time=`` from an XYZ header and convert fs to ps."""
    match = _TIME_PATTERN.search(header)
    return float(match.group(1)) * 1.0e-3 if match else math.nan


def read_header_lz_A(header: str) -> float:
    """Read the ninth lattice component (cell z length) from an XYZ header."""
    match = _LATTICE_PATTERN.search(header)
    if not match:
        return math.nan
    try:
        values = [float(value) for value in match.group(1).split()]
    except ValueError:
        return math.nan
    return values[8] if len(values) >= 9 else math.nan


def assign_bins(
    y: np.ndarray,
    y_min_a: float,
    y_max_a: float,
    bin_width_a: float,
    num_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return zero-based bin IDs and a channel-validity mask."""
    y = np.asarray(y, dtype=float)
    valid = (y >= y_min_a) & (y <= y_max_a)
    bin_id = np.floor((y - y_min_a) / bin_width_a).astype(int)
    bin_id = np.clip(bin_id, 0, num_bins - 1)
    return bin_id, valid


def read_water_flow_xyz(
    traj_file: Path,
    run_info: RunInfo,
    lower_wall_y_a: float,
    upper_wall_y_a: float,
    bin_width_a: float,
) -> RawData:
    """Stream the GPUMD XYZ trajectory and collect frame/bin statistics."""
    edges = build_bin_edges(lower_wall_y_a, upper_wall_y_a, bin_width_a)
    y_center_a = 0.5 * (edges[:-1] + edges[1:])
    num_bins = y_center_a.size

    amu_a2_fs2_to_ev = 103.6426965268
    kb_ev_per_k = 8.617333262145e-5
    mass_h = 1.0080000000
    mass_o = 15.9990000000

    z_region_min_a = run_info.force_region_min_A
    z_region_max_a = run_info.force_region_max_A
    if not math.isfinite(z_region_min_a):
        z_region_min_a = 0.0
    if not math.isfinite(z_region_max_a):
        z_region_max_a = 10.0

    fallback_interval_fs = math.nan
    if math.isfinite(run_info.time_step_fs) and math.isfinite(
        run_info.dump_interval_steps
    ):
        fallback_interval_fs = (
            run_info.time_step_fs * run_info.dump_interval_steps
        )

    vz_water: list[float] = []
    vz_oxygen: list[float] = []
    oxygen_counts: list[float] = []
    temperatures: list[float] = []
    header_times: list[float] = []
    bin_water_mass_frames: list[np.ndarray] = []
    bin_water_mvz_frames: list[np.ndarray] = []
    bin_oxygen_count_frames: list[np.ndarray] = []
    bin_oxygen_vz_sum_frames: list[np.ndarray] = []

    try:
        handle = traj_file.open("r", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise FileNotFoundError(f"Cannot open {traj_file}.") from exc

    with handle:
        while True:
            atom_count_line = handle.readline()
            if atom_count_line == "":
                break
            atom_count_line = atom_count_line.strip()
            if not atom_count_line:
                continue

            n_atoms_float = safe_float(atom_count_line)
            if (
                not math.isfinite(n_atoms_float)
                or n_atoms_float <= 0
                or not n_atoms_float.is_integer()
            ):
                raise ValueError(
                    f"Bad atom-count line in {traj_file}: {atom_count_line}"
                )
            n_atoms = int(n_atoms_float)

            header = handle.readline()
            if header == "":
                raise EOFError("Unexpected end of file after atom count.")

            species: list[str] = []
            coordinates_velocity = np.empty((n_atoms, 6), dtype=float)
            for atom_i in range(n_atoms):
                atom_line = handle.readline()
                if atom_line == "":
                    raise EOFError(
                        f"Unexpected end of file while reading frame "
                        f"{len(vz_water) + 1}."
                    )
                parts = atom_line.split()
                if len(parts) < 7:
                    raise ValueError(
                        f"Frame {len(vz_water) + 1}, atom {atom_i + 1}: "
                        "expected species x y z vx vy vz."
                    )
                species.append(parts[0])
                try:
                    coordinates_velocity[atom_i] = [
                        float(value) for value in parts[1:7]
                    ]
                except ValueError as exc:
                    raise ValueError(
                        f"Frame {len(vz_water) + 1}, atom {atom_i + 1}: "
                        "invalid numeric data."
                    ) from exc

            species_array = np.asarray(species, dtype="U8")
            y = coordinates_velocity[:, 1]
            z = coordinates_velocity[:, 2]
            vx = coordinates_velocity[:, 3]
            vy = coordinates_velocity[:, 4]
            vz = coordinates_velocity[:, 5]

            is_o = species_array == "O"
            is_h = species_array == "H"
            is_water = is_o | is_h
            in_channel = (y >= lower_wall_y_a) & (y <= upper_wall_y_a)
            is_channel_water = is_water & in_channel
            is_channel_o = is_o & in_channel

            mass = np.zeros(n_atoms, dtype=float)
            mass[is_o] = mass_o
            mass[is_h] = mass_h

            frame_vz_water = math.nan
            frame_temperature = math.nan
            water_mass_sum = float(np.sum(mass[is_channel_water]))
            if water_mass_sum > 0:
                channel_mass = mass[is_channel_water]
                channel_vx = vx[is_channel_water]
                channel_vy = vy[is_channel_water]
                channel_vz = vz[is_channel_water]

                frame_vz_water = float(
                    np.sum(channel_mass * channel_vz) / water_mass_sum
                )
                vcm_x = float(np.sum(channel_mass * channel_vx) / water_mass_sum)
                vcm_y = float(np.sum(channel_mass * channel_vy) / water_mass_sum)
                vcm_z = frame_vz_water
                thermal_v2 = (
                    (channel_vx - vcm_x) ** 2
                    + (channel_vy - vcm_y) ** 2
                    + (channel_vz - vcm_z) ** 2
                )
                kinetic_ev = 0.5 * amu_a2_fs2_to_ev * float(
                    np.sum(channel_mass * thermal_v2)
                )
                dof = 3 * int(np.count_nonzero(is_channel_water)) - 3
                if dof > 0:
                    frame_temperature = 2.0 * kinetic_ev / (dof * kb_ev_per_k)

            frame_vz_oxygen = (
                float(np.mean(vz[is_channel_o]))
                if np.any(is_channel_o)
                else math.nan
            )

            header_time_ps = read_header_time_ps(header)
            lz_a = read_header_lz_A(header)
            oxygen_z = z[is_o].copy()
            if math.isfinite(lz_a) and lz_a > 0.0:
                oxygen_z = oxygen_z - np.floor(oxygen_z / lz_a) * lz_a
            oxygen_count = float(
                np.count_nonzero(
                    (oxygen_z >= z_region_min_a)
                    & (oxygen_z < z_region_max_a)
                )
            )

            frame_bin_water_mass = np.zeros(num_bins, dtype=float)
            frame_bin_water_mvz = np.zeros(num_bins, dtype=float)
            water_y = y[is_water]
            water_vz_values = vz[is_water]
            water_mass_values = mass[is_water]
            water_bin_id, water_valid = assign_bins(
                water_y,
                lower_wall_y_a,
                upper_wall_y_a,
                bin_width_a,
                num_bins,
            )
            if np.any(water_valid):
                valid_ids = water_bin_id[water_valid]
                valid_mass = water_mass_values[water_valid]
                valid_vz = water_vz_values[water_valid]
                frame_bin_water_mass = np.bincount(
                    valid_ids, weights=valid_mass, minlength=num_bins
                ).astype(float)
                frame_bin_water_mvz = np.bincount(
                    valid_ids,
                    weights=valid_mass * valid_vz,
                    minlength=num_bins,
                ).astype(float)

            frame_bin_oxygen_count = np.zeros(num_bins, dtype=float)
            frame_bin_oxygen_vz_sum = np.zeros(num_bins, dtype=float)
            oxygen_y = y[is_o]
            oxygen_vz_values = vz[is_o]
            oxygen_bin_id, oxygen_valid = assign_bins(
                oxygen_y,
                lower_wall_y_a,
                upper_wall_y_a,
                bin_width_a,
                num_bins,
            )
            if np.any(oxygen_valid):
                valid_ids = oxygen_bin_id[oxygen_valid]
                valid_vz = oxygen_vz_values[oxygen_valid]
                frame_bin_oxygen_count = np.bincount(
                    valid_ids, minlength=num_bins
                ).astype(float)
                frame_bin_oxygen_vz_sum = np.bincount(
                    valid_ids, weights=valid_vz, minlength=num_bins
                ).astype(float)

            vz_water.append(frame_vz_water)
            vz_oxygen.append(frame_vz_oxygen)
            oxygen_counts.append(oxygen_count)
            temperatures.append(frame_temperature)
            header_times.append(header_time_ps)
            bin_water_mass_frames.append(frame_bin_water_mass)
            bin_water_mvz_frames.append(frame_bin_water_mvz)
            bin_oxygen_count_frames.append(frame_bin_oxygen_count)
            bin_oxygen_vz_sum_frames.append(frame_bin_oxygen_vz_sum)

    frames_read = len(vz_water)
    vz_water_array = np.asarray(vz_water, dtype=float)
    vz_oxygen_array = np.asarray(vz_oxygen, dtype=float)
    oxygen_count_array = np.asarray(oxygen_counts, dtype=float)
    temperature_array = np.asarray(temperatures, dtype=float)
    header_time_array = np.asarray(header_times, dtype=float)

    if frames_read:
        bin_water_mass_array = np.vstack(bin_water_mass_frames)
        bin_water_mvz_array = np.vstack(bin_water_mvz_frames)
        bin_oxygen_count_array = np.vstack(bin_oxygen_count_frames)
        bin_oxygen_vz_sum_array = np.vstack(bin_oxygen_vz_sum_frames)
    else:
        empty_shape = (0, num_bins)
        bin_water_mass_array = np.empty(empty_shape, dtype=float)
        bin_water_mvz_array = np.empty(empty_shape, dtype=float)
        bin_oxygen_count_array = np.empty(empty_shape, dtype=float)
        bin_oxygen_vz_sum_array = np.empty(empty_shape, dtype=float)

    finite_header_times = header_time_array[np.isfinite(header_time_array)]
    if finite_header_times.size >= 2:
        frame_interval_ps = float(np.median(np.diff(finite_header_times)))
    elif math.isfinite(fallback_interval_fs):
        frame_interval_ps = fallback_interval_fs * 1.0e-3
    else:
        frame_interval_ps = math.nan

    if math.isfinite(frame_interval_ps):
        time_ps = np.arange(1, frames_read + 1, dtype=float) * frame_interval_ps
    elif finite_header_times.size == frames_read and frames_read > 0:
        time_ps = header_time_array - header_time_array[0]
    else:
        time_ps = np.arange(1, frames_read + 1, dtype=float)

    return RawData(
        time_ps=time_ps,
        header_time_ps=header_time_array,
        vz_water_A_per_fs=vz_water_array,
        vz_oxygen_A_per_fs=vz_oxygen_array,
        oxygen_count_z_region_by_frame=oxygen_count_array,
        avg_oxygen_count_z_region_all=mean_valid(oxygen_count_array),
        z_region_min_A=z_region_min_a,
        z_region_max_A=z_region_max_a,
        temperature_K=temperature_array,
        y_center_A=y_center_a,
        bin_width_A=bin_width_a,
        bin_water_mass_by_frame=bin_water_mass_array,
        bin_water_mvz_by_frame=bin_water_mvz_array,
        bin_oxygen_count_by_frame=bin_oxygen_count_array,
        bin_oxygen_vz_sum_by_frame=bin_oxygen_vz_sum_array,
        frames_read=frames_read,
        frame_interval_ps=frame_interval_ps,
        frame_interval_fs=frame_interval_ps * 1.0e3,
    )


def moving_mean_omit_nan(values: np.ndarray, window: int) -> np.ndarray:
    """Centered moving mean approximating MATLAB ``movmean(...,'omitnan')``."""
    values = np.asarray(values, dtype=float)
    n_values = values.size
    if n_values == 0:
        return values.copy()

    window = max(1, min(int(window), n_values))
    left = (window - 1) // 2
    right = window // 2

    finite = np.isfinite(values)
    sums = np.concatenate(([0.0], np.cumsum(np.where(finite, values, 0.0))))
    counts = np.concatenate(([0], np.cumsum(finite.astype(int))))
    output = np.full(n_values, np.nan, dtype=float)

    for index in range(n_values):
        start = max(0, index - left)
        stop = min(n_values, index + right + 1)
        count = counts[stop] - counts[start]
        if count > 0:
            output[index] = (sums[stop] - sums[start]) / count
    return output


def detect_steady_start(
    time_ps: np.ndarray,
    vz_a_per_fs: np.ndarray,
    smooth_window_frames: int,
    tail_fraction: float,
    tolerance_fraction: float,
    required_fraction: float,
    minimum_steady_fraction: float,
    fallback_discard_time_ps: float,
    frame_interval_ps: float,
) -> SteadyDetection:
    """Detect the first frame whose remaining smoothed velocity is steady."""
    n_frames = int(vz_a_per_fs.size)
    if n_frames < 1:
        raise ValueError("Steady-state detection requires at least one frame.")

    smooth_window_used = max(1, min(smooth_window_frames, n_frames))
    vz_smooth_a_per_fs = moving_mean_omit_nan(
        vz_a_per_fs, smooth_window_used
    )
    vz_smooth_m_per_s = vz_smooth_a_per_fs * 1.0e5

    tail_frames = max(1, matlab_round_positive(tail_fraction * n_frames))
    tail_start_index = max(0, n_frames - tail_frames)
    v_ref_m_per_s = mean_valid(vz_smooth_m_per_s[tail_start_index:])

    band_low_m_per_s = math.nan
    band_high_m_per_s = math.nan
    steady_start_index: int | None = None
    band_fraction_after_start = math.nan
    steady_detection_failed = True

    if math.isfinite(v_ref_m_per_s) and abs(v_ref_m_per_s) > np.finfo(float).eps:
        band_a = v_ref_m_per_s * (1.0 - tolerance_fraction)
        band_b = v_ref_m_per_s * (1.0 + tolerance_fraction)
        band_low_m_per_s = min(band_a, band_b)
        band_high_m_per_s = max(band_a, band_b)

        in_band = (
            np.isfinite(vz_smooth_m_per_s)
            & (vz_smooth_m_per_s >= band_low_m_per_s)
            & (vz_smooth_m_per_s <= band_high_m_per_s)
        )

        min_steady_frames = max(
            10, matlab_round_positive(minimum_steady_fraction * n_frames)
        )
        last_candidate_matlab = max(1, n_frames - min_steady_frames + 1)
        for candidate_index in range(last_candidate_matlab):
            fraction = float(np.mean(in_band[candidate_index:]))
            if fraction >= required_fraction:
                steady_start_index = candidate_index
                band_fraction_after_start = fraction
                steady_detection_failed = False
                break

    if steady_detection_failed:
        if math.isfinite(frame_interval_ps) and frame_interval_ps > 0:
            fallback_discard_frames = matlab_round_positive(
                fallback_discard_time_ps / frame_interval_ps
            )
        else:
            fallback_discard_frames = 0
        fallback_discard_frames = min(
            max(fallback_discard_frames, 0), max(n_frames - 1, 0)
        )
        discard_equil_frames = fallback_discard_frames
        steady_start_index = discard_equil_frames

        if math.isfinite(band_low_m_per_s):
            in_band = (
                np.isfinite(vz_smooth_m_per_s)
                & (vz_smooth_m_per_s >= band_low_m_per_s)
                & (vz_smooth_m_per_s <= band_high_m_per_s)
            )
            band_fraction_after_start = float(
                np.mean(in_band[steady_start_index:])
            )
    else:
        assert steady_start_index is not None
        discard_equil_frames = steady_start_index

    assert steady_start_index is not None
    if 0 < discard_equil_frames <= time_ps.size:
        discard_equil_time_ps = float(time_ps[discard_equil_frames - 1])
    else:
        discard_equil_time_ps = 0.0

    return SteadyDetection(
        vz_smooth_A_per_fs=vz_smooth_a_per_fs,
        vz_smooth_m_per_s=vz_smooth_m_per_s,
        smooth_window_used=smooth_window_used,
        tail_fraction=tail_fraction,
        tail_frames=tail_frames,
        tail_start_frame=tail_start_index + 1,
        tolerance_fraction=tolerance_fraction,
        required_fraction=required_fraction,
        minimum_steady_fraction=minimum_steady_fraction,
        v_ref_m_per_s=v_ref_m_per_s,
        band_low_m_per_s=band_low_m_per_s,
        band_high_m_per_s=band_high_m_per_s,
        steady_start_frame=steady_start_index + 1,
        discard_equil_frames=discard_equil_frames,
        discard_equil_time_ps=discard_equil_time_ps,
        band_fraction_after_start=band_fraction_after_start,
        steady_detection_failed=steady_detection_failed,
        fallback_discard_time_ps=fallback_discard_time_ps,
    )


def compute_steady_results(
    raw: RawData,
    detection: SteadyDetection,
    tau0_pa: float,
    v0_m_per_s: float,
    mu_pa_s: float,
) -> SteadyResult:
    """Average the detected steady frames and calculate friction/slip values."""
    steady_start_index = min(
        max(detection.discard_equil_frames, 0), raw.frames_read - 1
    )
    steady_slice = slice(steady_start_index, raw.frames_read)
    steady_frames = raw.frames_read - steady_start_index

    bin_water_mass_sum = np.sum(
        raw.bin_water_mass_by_frame[steady_slice, :], axis=0
    )
    bin_water_mvz_sum = np.sum(
        raw.bin_water_mvz_by_frame[steady_slice, :], axis=0
    )
    bin_oxygen_count_sum = np.sum(
        raw.bin_oxygen_count_by_frame[steady_slice, :], axis=0
    )
    bin_oxygen_vz_sum = np.sum(
        raw.bin_oxygen_vz_sum_by_frame[steady_slice, :], axis=0
    )

    vz_profile_water = np.full(raw.y_center_A.size, np.nan, dtype=float)
    has_water_mass = bin_water_mass_sum > 0
    vz_profile_water[has_water_mass] = (
        bin_water_mvz_sum[has_water_mass] / bin_water_mass_sum[has_water_mass]
    )

    vz_profile_oxygen = np.full(raw.y_center_A.size, np.nan, dtype=float)
    has_oxygen = bin_oxygen_count_sum > 0
    vz_profile_oxygen[has_oxygen] = (
        bin_oxygen_vz_sum[has_oxygen] / bin_oxygen_count_sum[has_oxygen]
    )

    avg_water_molecules_per_bin = bin_oxygen_count_sum / steady_frames
    vs_a_per_fs = mean_valid(raw.vz_water_A_per_fs[steady_slice])
    vs_oxygen_a_per_fs = mean_valid(raw.vz_oxygen_A_per_fs[steady_slice])
    vs_m_per_s = vs_a_per_fs * 1.0e5
    vs_oxygen_m_per_s = vs_oxygen_a_per_fs * 1.0e5

    if math.isfinite(vs_m_per_s) and abs(vs_m_per_s) > np.finfo(float).eps:
        tau_pa = tau0_pa * np.arcsinh(vs_m_per_s / v0_m_per_s)
        lambda_pa_s_per_m = tau_pa / vs_m_per_s
        slip_length_m = mu_pa_s / lambda_pa_s_per_m
    else:
        tau_pa = math.nan
        lambda_pa_s_per_m = math.nan
        slip_length_m = math.nan

    steady_time_ps = (
        steady_frames * raw.frame_interval_ps
        if math.isfinite(raw.frame_interval_ps)
        else math.nan
    )

    return SteadyResult(
        steady_start_frame=steady_start_index + 1,
        steady_frames=steady_frames,
        steady_time_ps=steady_time_ps,
        average_temperature_K=mean_valid(raw.temperature_K[steady_slice]),
        avg_oxygen_count_z_region_all=mean_valid(
            raw.oxygen_count_z_region_by_frame
        ),
        avg_oxygen_count_z_region_steady=mean_valid(
            raw.oxygen_count_z_region_by_frame[steady_slice]
        ),
        vz_profile_water_A_per_fs=vz_profile_water,
        vz_profile_oxygen_A_per_fs=vz_profile_oxygen,
        avg_water_molecules_per_bin=avg_water_molecules_per_bin,
        vs_A_per_fs=vs_a_per_fs,
        vs_m_per_s=vs_m_per_s,
        vs_oxygen_A_per_fs=vs_oxygen_a_per_fs,
        vs_oxygen_m_per_s=vs_oxygen_m_per_s,
        tau0_Pa=tau0_pa,
        v0_m_per_s=v0_m_per_s,
        mu_Pa_s=mu_pa_s,
        tau_Pa=float(tau_pa),
        tau_MPa=float(tau_pa) * 1.0e-6,
        lambda_Pa_s_per_m=float(lambda_pa_s_per_m),
        slip_length_m=float(slip_length_m),
        slip_length_nm=float(slip_length_m) * 1.0e9,
        slip_length_A=float(slip_length_m) * 1.0e10,
    )


def make_figure(
    out_png: Path,
    raw: RawData,
    result: SteadyResult,
    detection: SteadyDetection,
    lower_wall_y_a: float,
    upper_wall_y_a: float,
) -> None:
    """Save the same two diagnostic plots produced by the MATLAB script."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), constrained_layout=True)

    axis = axes[0]
    time_ps = raw.time_ps
    vz_water_m_per_s = raw.vz_water_A_per_fs * 1.0e5
    if math.isfinite(detection.band_low_m_per_s) and math.isfinite(
        detection.band_high_m_per_s
    ):
        axis.axhspan(
            detection.band_low_m_per_s,
            detection.band_high_m_per_s,
            alpha=0.25,
            label="2% band",
        )
    axis.plot(time_ps, vz_water_m_per_s, linewidth=0.7, label="raw <v_z>")
    axis.plot(
        time_ps,
        detection.vz_smooth_m_per_s,
        linewidth=1.5,
        label="smoothed <v_z>",
    )
    if math.isfinite(detection.v_ref_m_per_s):
        axis.axhline(
            detection.v_ref_m_per_s,
            linestyle="--",
            linewidth=1.1,
            label="last 10% mean",
        )
    steady_start_time = raw.time_ps[result.steady_start_frame - 1]
    axis.axvline(
        steady_start_time,
        linestyle="--",
        linewidth=1.0,
        label="steady start",
    )
    axis.grid(True)
    axis.set_xlabel("production time (ps)")
    axis.set_ylabel("<v_z> in channel (m/s)")
    axis.set_title(
        "Channel average velocity, "
        f"{lower_wall_y_a:.3g} <= y <= {upper_wall_y_a:.3g} A, "
        f"steady start frame {result.steady_start_frame}"
    )
    axis.legend(loc="best")
    if time_ps.size > 1:
        axis.set_xlim(time_ps[0], time_ps[-1])

    axis = axes[1]
    axis.plot(
        raw.y_center_A,
        result.vz_profile_water_A_per_fs * 1.0e5,
        "-o",
        linewidth=1.4,
        markersize=3,
        label="water mass-weighted",
    )
    axis.plot(
        raw.y_center_A,
        result.vz_profile_oxygen_A_per_fs * 1.0e5,
        "-s",
        linewidth=1.0,
        markersize=3,
        label="oxygen check",
    )
    axis.axvline(
        lower_wall_y_a, linestyle="--", linewidth=0.8, label="channel min"
    )
    axis.axvline(
        upper_wall_y_a, linestyle="-.", linewidth=0.8, label="channel max"
    )
    axis.grid(True)
    axis.set_xlabel("y (A)")
    axis.set_ylabel("steady v_z(y) (m/s)")
    axis.set_title(
        f"Steady velocity profile, {lower_wall_y_a:.3g} <= y <= "
        f"{upper_wall_y_a:.3g} A"
    )
    axis.legend(loc="best")
    axis.set_xlim(lower_wall_y_a, upper_wall_y_a)

    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def write_summary_file(
    out_summary: Path,
    raw: RawData,
    result: SteadyResult,
    detection: SteadyDetection,
    run_info: RunInfo,
    lower_wall_y_a: float,
    upper_wall_y_a: float,
) -> None:
    """Write a text summary matching the MATLAB output structure."""
    try:
        handle = out_summary.open("w", encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Cannot write {out_summary}.") from exc

    with handle:
        handle.write("Friction-coefficient slip analysis\n")
        handle.write("==================================\n\n")
        handle.write("Slip definition: ls = mu / lambda, lambda = tau / vs\n")
        handle.write("Stress model: tau = tau0 * asinh(vs / v0)\n")
        handle.write("vz(y) is only used as a plug-flow diagnostic.\n\n")

        handle.write(f"actual_total_frames_read = {raw.frames_read}\n")
        handle.write(
            f"expected_frames_from_run_in = {run_info.expected_frames:.12g}\n"
        )
        handle.write(f"frame_interval_fs = {raw.frame_interval_fs:.12g}\n")
        handle.write(f"frame_interval_ps = {raw.frame_interval_ps:.12g}\n")
        handle.write(
            "production_time_ps_from_frames = "
            f"{raw.frames_read * raw.frame_interval_ps:.12g}\n"
        )
        handle.write(f"force_element = {run_info.force_element}\n")
        handle.write(
            f"force_region_min_A = {run_info.force_region_min_A:.12g}\n"
        )
        handle.write(
            f"force_region_max_A = {run_info.force_region_max_A:.12g}\n"
        )
        handle.write(f"force_eV_per_A = {run_info.force_eV_per_A:.12g}\n")
        handle.write(
            "avg_oxygen_count_z_region_all_frames = "
            f"{result.avg_oxygen_count_z_region_all:.12g}\n"
        )
        handle.write(
            "avg_oxygen_count_z_region_steady_frames = "
            f"{result.avg_oxygen_count_z_region_steady:.12g}\n"
        )
        handle.write(f"lower_wall_y_A = {lower_wall_y_a:.12g}\n")
        handle.write(f"upper_wall_y_A = {upper_wall_y_a:.12g}\n\n")

        handle.write("Steady-state detection from <vz>(t):\n")
        handle.write(
            f"smooth_window_frames = {detection.smooth_window_used}\n"
        )
        handle.write(
            f"steady_tail_fraction = {detection.tail_fraction:.12g}\n"
        )
        handle.write(f"steady_tail_frames = {detection.tail_frames}\n")
        handle.write(
            "steady_tolerance_fraction = "
            f"{detection.tolerance_fraction:.12g}\n"
        )
        handle.write(
            "steady_required_fraction = "
            f"{detection.required_fraction:.12g}\n"
        )
        handle.write(
            "minimum_steady_fraction = "
            f"{detection.minimum_steady_fraction:.12g}\n"
        )
        handle.write(
            f"steady_detection_failed = {int(detection.steady_detection_failed)}\n"
        )
        handle.write(f"v_ref_m_per_s = {detection.v_ref_m_per_s:.12g}\n")
        handle.write(
            "steady_band_low_m_per_s = "
            f"{detection.band_low_m_per_s:.12g}\n"
        )
        handle.write(
            "steady_band_high_m_per_s = "
            f"{detection.band_high_m_per_s:.12g}\n"
        )
        handle.write(
            "band_fraction_after_start = "
            f"{detection.band_fraction_after_start:.12g}\n"
        )
        handle.write(
            f"steady_start_frame = {detection.steady_start_frame}\n"
        )
        handle.write(
            "discarded_equilibration_frames = "
            f"{detection.discard_equil_frames}\n"
        )
        handle.write(
            "discarded_equilibration_time_ps = "
            f"{detection.discard_equil_time_ps:.12g}\n"
        )
        handle.write(
            f"effective_steady_state_frames = {result.steady_frames}\n"
        )
        handle.write(
            "effective_steady_state_time_ps = "
            f"{result.steady_time_ps:.12g}\n\n"
        )

        handle.write("Friction-slip result:\n")
        handle.write(f"target_tau0_Pa = {result.tau0_Pa:.12g}\n")
        handle.write(f"target_tau0_MPa = {result.tau0_Pa * 1.0e-6:.12g}\n")
        handle.write(f"target_v0_m_per_s = {result.v0_m_per_s:.12g}\n")
        handle.write(f"mu_Pa_s = {result.mu_Pa_s:.12g}\n")
        handle.write(f"mu_mPa_s = {result.mu_Pa_s * 1.0e3:.12g}\n")
        handle.write(f"vs_A_per_fs = {result.vs_A_per_fs:.12g}\n")
        handle.write(f"vs_m_per_s = {result.vs_m_per_s:.12g}\n")
        handle.write(
            f"vs_oxygen_check_A_per_fs = {result.vs_oxygen_A_per_fs:.12g}\n"
        )
        handle.write(
            f"vs_oxygen_check_m_per_s = {result.vs_oxygen_m_per_s:.12g}\n"
        )
        handle.write(f"tau_Pa = {result.tau_Pa:.12g}\n")
        handle.write(f"tau_MPa = {result.tau_MPa:.12g}\n")
        handle.write(
            f"lambda_Pa_s_per_m = {result.lambda_Pa_s_per_m:.12g}\n"
        )
        handle.write(f"slip_length_m = {result.slip_length_m:.12g}\n")
        handle.write(f"slip_length_nm = {result.slip_length_nm:.12g}\n")
        handle.write(f"slip_length_A = {result.slip_length_A:.12g}\n")
        handle.write(
            f"average_temperature_K = {result.average_temperature_K:.12g}\n\n"
        )

        handle.write("Average water molecules per bin:\n")
        handle.write("bin_index y_center_A avg_water_molecules\n")
        for index, (y_center, molecule_count) in enumerate(
            zip(raw.y_center_A, result.avg_water_molecules_per_bin), start=1
        ):
            handle.write(f"{index} {y_center:.12g} {molecule_count:.12g}\n")

        handle.write("\nSteady velocity profile for plug-flow diagnosis:\n")
        handle.write(
            "bin_index y_center_A vz_water_m_per_s "
            "vz_oxygen_m_per_s avg_water_molecules\n"
        )
        for index in range(raw.y_center_A.size):
            handle.write(
                f"{index + 1} {raw.y_center_A[index]:.12g} "
                f"{result.vz_profile_water_A_per_fs[index] * 1.0e5:.12g} "
                f"{result.vz_profile_oxygen_A_per_fs[index] * 1.0e5:.12g} "
                f"{result.avg_water_molecules_per_bin[index]:.12g}\n"
            )


def dataclass_to_mat_struct(instance: Any) -> dict[str, Any]:
    """Convert a dataclass to a SciPy-savemat-compatible dictionary."""
    data = asdict(instance)
    for key, value in list(data.items()):
        if isinstance(value, bool):
            data[key] = int(value)
    return data


def save_mat_file(
    out_mat: Path,
    raw: RawData,
    result: SteadyResult,
    detection: SteadyDetection,
    run_info: RunInfo,
    lower_wall_y_a: float,
    upper_wall_y_a: float,
) -> None:
    """Save flattened variables and nested structs like the MATLAB script."""
    matlab_data: dict[str, Any] = {
        "time_ps": raw.time_ps,
        "vz_water_A_per_fs": raw.vz_water_A_per_fs,
        "vz_oxygen_A_per_fs": raw.vz_oxygen_A_per_fs,
        "temperature_K": raw.temperature_K,
        "y_center_A": raw.y_center_A,
        "vz_profile_water_A_per_fs": result.vz_profile_water_A_per_fs,
        "vz_profile_oxygen_A_per_fs": result.vz_profile_oxygen_A_per_fs,
        "avg_water_molecules_per_bin": result.avg_water_molecules_per_bin,
        "oxygen_count_z_region_by_frame": raw.oxygen_count_z_region_by_frame,
        "avg_oxygen_count_z_region_all": result.avg_oxygen_count_z_region_all,
        "avg_oxygen_count_z_region_steady": result.avg_oxygen_count_z_region_steady,
        "force_eV_per_A": run_info.force_eV_per_A,
        "frames_read": raw.frames_read,
        "frame_interval_ps": raw.frame_interval_ps,
        "discard_equil_frames": detection.discard_equil_frames,
        "discard_equil_time_ps": detection.discard_equil_time_ps,
        "steady_frames": result.steady_frames,
        "steady_time_ps": result.steady_time_ps,
        "v_ref_m_per_s": detection.v_ref_m_per_s,
        "steady_band_low_m_per_s": detection.band_low_m_per_s,
        "steady_band_high_m_per_s": detection.band_high_m_per_s,
        "steady_band_fraction": detection.band_fraction_after_start,
        "vs_A_per_fs": result.vs_A_per_fs,
        "vs_m_per_s": result.vs_m_per_s,
        "tau_Pa": result.tau_Pa,
        "tau_MPa": result.tau_MPa,
        "lambda_Pa_s_per_m": result.lambda_Pa_s_per_m,
        "mu_Pa_s": result.mu_Pa_s,
        "slip_length_m": result.slip_length_m,
        "slip_length_nm": result.slip_length_nm,
        "slip_length_A": result.slip_length_A,
        "average_temperature_K": result.average_temperature_K,
        "lower_wall_y_A": lower_wall_y_a,
        "upper_wall_y_A": upper_wall_y_a,
        "tau0_Pa": result.tau0_Pa,
        "v0_m_per_s": result.v0_m_per_s,
        "run_info": dataclass_to_mat_struct(run_info),
        "raw": dataclass_to_mat_struct(raw),
        "detection": dataclass_to_mat_struct(detection),
        "result": dataclass_to_mat_struct(result),
    }
    savemat(out_mat, matlab_data, long_field_names=True, do_compression=True)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    run_file = script_dir / "run.in"
    model_file = script_dir / "model.xyz"
    traj_file = script_dir / "water_flow.xyz"

    if not run_file.is_file():
        raise FileNotFoundError(f"Cannot find run.in in {script_dir}.")
    if not model_file.is_file():
        raise FileNotFoundError(f"Cannot find model.xyz in {script_dir}.")
    if not traj_file.is_file():
        raise FileNotFoundError(
            "Cannot find water_flow.xyz. Run GPUMD in this folder first, "
            "then run this Python script."
        )

    run_info = read_run_info(run_file, "water_flow.xyz")
    lower_wall_y_a = CHANNEL_Y_MIN_A
    upper_wall_y_a = CHANNEL_Y_MAX_A

    raw = read_water_flow_xyz(
        traj_file,
        run_info,
        lower_wall_y_a,
        upper_wall_y_a,
        BIN_WIDTH_A,
    )
    if raw.frames_read < 1:
        raise RuntimeError("No frames were read from water_flow.xyz.")
    if (
        math.isfinite(run_info.expected_frames)
        and raw.frames_read < run_info.expected_frames
    ):
        warnings.warn(
            f"Only {raw.frames_read} frames were found, but "
            f"{int(run_info.expected_frames)} frames are expected from run.in. "
            "The analysis uses the available frames.",
            RuntimeWarning,
        )

    detection = detect_steady_start(
        raw.time_ps,
        raw.vz_water_A_per_fs,
        SMOOTH_WINDOW_FRAMES,
        STEADY_TAIL_FRACTION,
        STEADY_TOLERANCE_FRACTION,
        STEADY_REQUIRED_FRACTION,
        MINIMUM_STEADY_FRACTION,
        FALLBACK_DISCARD_TIME_PS,
        raw.frame_interval_ps,
    )
    result = compute_steady_results(raw, detection, TAU0_PA, V0_M_PER_S, MU_PA_S)

    out_png = script_dir / "friction_slip_single.png"
    out_mat = script_dir / "friction_slip_single.mat"
    out_summary = script_dir / "friction_slip_single_summary.txt"

    make_figure(
        out_png,
        raw,
        result,
        detection,
        lower_wall_y_a,
        upper_wall_y_a,
    )
    write_summary_file(
        out_summary,
        raw,
        result,
        detection,
        run_info,
        lower_wall_y_a,
        upper_wall_y_a,
    )
    save_mat_file(
        out_mat,
        raw,
        result,
        detection,
        run_info,
        lower_wall_y_a,
        upper_wall_y_a,
    )

    print(f"Actual total frames read:       {raw.frames_read}")
    print(f"Frame interval:                 {raw.frame_interval_ps:.8g} ps")
    print(f"Force:                          {run_info.force_eV_per_A:.8g} eV/A")
    print(
        f"Avg O in {run_info.force_region_min_A:.8g} <= z < "
        f"{run_info.force_region_max_A:.8g} A:    "
        f"{result.avg_oxygen_count_z_region_all:.8g} (all), "
        f"{result.avg_oxygen_count_z_region_steady:.8g} (steady)"
    )
    print(
        f"Auto discarded frames:          {detection.discard_equil_frames} "
        f"({detection.discard_equil_time_ps:.8g} ps)"
    )
    print(
        f"Effective steady-state frames:  {result.steady_frames} "
        f"({result.steady_time_ps:.8g} ps)"
    )
    print(
        f"Channel y range:                {lower_wall_y_a:.8g} A to "
        f"{upper_wall_y_a:.8g} A"
    )
    print(f"Steady average flow vs:         {result.vs_m_per_s:.8g} m/s")
    print(f"tau:                            {result.tau_MPa:.8g} MPa")
    print(
        f"lambda:                         {result.lambda_Pa_s_per_m:.8g} "
        "Pa*s/m"
    )
    print(f"Slip length:                    {result.slip_length_nm:.8g} nm")
    print(f"Saved figure:                   {out_png}")
    print(f"Saved data:                     {out_mat}")
    print(f"Saved summary:                  {out_summary}")


if __name__ == "__main__":
    main()
