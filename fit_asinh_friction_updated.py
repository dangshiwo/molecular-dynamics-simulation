# -*- coding: utf-8 -*-
"""
使用反双曲正弦模型拟合滑移速度与摩擦切应力：

    tau / tau0 = asinh(vs / v0)

即：

    tau(vs) = tau0 * asinh(vs / v0)

数据说明：
    force         外加力，单位 eV/Å
    vs            滑移速度，单位 m/s
    tau           摩擦切应力，单位 MPa
    slip_length   滑移距离，单位 nm

本程序不绘图，只输出：
    1. 拟合参数 tau0、v0
    2. 拟合函数
    3. 决定系数 R^2
    4. vs = 0 时的斜率
    5. 每个数据点的拟合值和残差
    6. 文本结果与 CSV 结果
"""

from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


# ============================================================
# 1. 原始数据
# ============================================================

# 外加力，单位 eV/Å
FORCE = np.array(
    [0.0010, 0.0015, 0.0020, 0.0025, 0.0030, 0.0035, 0.0040, 0.0080],
    dtype=float
)

# 滑移速度，单位 m/s
VS = np.array(
    [18.15, 27.53, 43.14, 62.53, 85.94, 126.31, 159.54, 617.24],
    dtype=float
)

# 摩擦切应力，单位 MPa
TAU = np.array(
    [0.26, 0.39, 0.57, 0.76, 0.95, 1.19, 1.34, 2.26],
    dtype=float
)

# 滑移距离，单位 nm
SLIP_LENGTH = np.array(
    [59.20, 60.88, 64.64, 70.30, 77.75, 91.01, 101.85, 233.83],
    dtype=float
)


# ============================================================
# 2. 可调整拟合参数
# ============================================================

# 初始猜测值
# tau0 单位：MPa
# v0 单位：m/s
INITIAL_TAU0 = 0.8
INITIAL_V0 = 50.0

# 参数边界
# 默认限制 tau0 > 0、v0 > 0
LOWER_BOUNDS = (1.0e-15, 1.0e-15)
UPPER_BOUNDS = (np.inf, np.inf)

# 输出文件
RESULT_TXT = "asinh_fit_result.txt"
RESULT_CSV = "asinh_fit_data.csv"


# ============================================================
# 3. 模型与计算函数
# ============================================================

def asinh_model(vs: np.ndarray, tau0: float, v0: float) -> np.ndarray:
    """
    摩擦切应力模型：

        tau(vs) = tau0 * asinh(vs / v0)
    """
    return tau0 * np.arcsinh(vs / v0)


def calculate_r_squared(
    measured: np.ndarray,
    predicted: np.ndarray
) -> float:
    """
    计算决定系数 R^2。
    """
    residual_sum = np.sum((measured - predicted) ** 2)
    total_sum = np.sum((measured - np.mean(measured)) ** 2)

    if np.isclose(total_sum, 0.0):
        return np.nan

    return 1.0 - residual_sum / total_sum


def validate_data() -> None:
    """
    检查四组数据的长度和数值有效性。
    """
    lengths = {
        FORCE.size,
        VS.size,
        TAU.size,
        SLIP_LENGTH.size
    }

    if len(lengths) != 1:
        raise ValueError("FORCE、VS、TAU 和 SLIP_LENGTH 的数据个数必须相同。")

    if VS.size < 3:
        raise ValueError("至少需要 3 组数据进行双参数拟合。")

    all_data = np.column_stack((FORCE, VS, TAU, SLIP_LENGTH))

    if not np.all(np.isfinite(all_data)):
        raise ValueError("数据中存在 NaN 或无穷大。")

    if np.any(VS < 0):
        raise ValueError("当前模型按正滑移速度处理，VS 中不应存在负值。")


# ============================================================
# 4. 主程序
# ============================================================

def main() -> None:
    validate_data()

    fitted_parameters, covariance = curve_fit(
        asinh_model,
        VS,
        TAU,
        p0=(INITIAL_TAU0, INITIAL_V0),
        bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
        maxfev=100000
    )

    tau0, v0 = fitted_parameters

    parameter_std = np.sqrt(np.diag(covariance))
    tau0_std, v0_std = parameter_std

    tau_fitted = asinh_model(VS, tau0, v0)
    residual = TAU - tau_fitted
    relative_error_percent = residual / TAU * 100.0

    r_squared = calculate_r_squared(TAU, tau_fitted)
    rmse = np.sqrt(np.mean(residual ** 2))
    mae = np.mean(np.abs(residual))

    slope_at_zero = tau0 / v0

    function_text = (
        f"tau(vs) = {tau0:.10g} * asinh(vs / {v0:.10g}) MPa"
    )

    normalized_function_text = (
        f"tau / {tau0:.10g} = asinh(vs / {v0:.10g})"
    )

    derivative_text = (
        "d(tau)/d(vs) = "
        f"{tau0:.10g} / "
        f"[{v0:.10g} * sqrt(1 + (vs/{v0:.10g})^2)]"
    )

    lines = [
        "反双曲正弦模型拟合结果",
        "=" * 78,
        "",
        "拟合模型：",
        "tau / tau0 = asinh(vs / v0)",
        "",
        f"tau0 = {tau0:.10g} MPa",
        f"tau0 标准差 = {tau0_std:.10g} MPa",
        f"v0 = {v0:.10g} m/s",
        f"v0 标准差 = {v0_std:.10g} m/s",
        "",
        f"R^2 = {r_squared:.10g}",
        f"RMSE = {rmse:.10g} MPa",
        f"MAE = {mae:.10g} MPa",
        "",
        "拟合函数：",
        function_text,
        "",
        "归一化拟合函数：",
        normalized_function_text,
        "",
        "导数函数：",
        derivative_text,
        "",
        "vs = 0 时的斜率：",
        f"d(tau)/d(vs)|_(vs=0) = tau0/v0 = {slope_at_zero:.10g} MPa/(m/s)",
        f"                         = {slope_at_zero:.10g} MPa·s/m",
        "",
        "逐点拟合结果：",
        (
            f"{'序号':>4s} "
            f"{'Force(eV/Å)':>14s} "
            f"{'vs(m/s)':>12s} "
            f"{'tau(MPa)':>12s} "
            f"{'拟合tau(MPa)':>15s} "
            f"{'残差(MPa)':>12s} "
            f"{'相对误差(%)':>14s} "
            f"{'滑移距离(nm)':>14s}"
        )
    ]

    for index, values in enumerate(
        zip(
            FORCE,
            VS,
            TAU,
            tau_fitted,
            residual,
            relative_error_percent,
            SLIP_LENGTH
        ),
        start=1
    ):
        force, vs, tau, tau_fit, res, rel_err, slip_length = values

        lines.append(
            f"{index:4d} "
            f"{force:14.6f} "
            f"{vs:12.4f} "
            f"{tau:12.6f} "
            f"{tau_fit:15.6f} "
            f"{res:12.6f} "
            f"{rel_err:14.6f} "
            f"{slip_length:14.4f}"
        )

    result_text = "\n".join(lines)

    print(result_text)

    Path(RESULT_TXT).write_text(result_text, encoding="utf-8")

    csv_header = (
        "index,force_eV_per_A,vs_m_per_s,tau_MPa,"
        "tau_fitted_MPa,residual_MPa,relative_error_percent,"
        "slip_length_nm"
    )

    csv_data = np.column_stack(
        (
            np.arange(1, FORCE.size + 1),
            FORCE,
            VS,
            TAU,
            tau_fitted,
            residual,
            relative_error_percent,
            SLIP_LENGTH
        )
    )

    np.savetxt(
        RESULT_CSV,
        csv_data,
        delimiter=",",
        header=csv_header,
        comments="",
        fmt=[
            "%d",
            "%.8f",
            "%.8f",
            "%.8f",
            "%.8f",
            "%.8f",
            "%.8f",
            "%.8f"
        ]
    )

    print()
    print(f"文本结果已保存：{Path(RESULT_TXT).resolve()}")
    print(f"逐点数据已保存：{Path(RESULT_CSV).resolve()}")


if __name__ == "__main__":
    main()
