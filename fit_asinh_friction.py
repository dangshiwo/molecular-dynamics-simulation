# -*- coding: utf-8 -*-
"""
使用反双曲正弦模型拟合滑移速度与摩擦切应力：

    tau / tau0 = asinh(vs / v0)

即：

    tau(vs) = tau0 * asinh(vs / v0)

数据格式：
    第1列：滑移速度 vs，单位 m/s
    第2列：摩擦切应力 tau，单位 MPa

程序输出：
    1. 拟合参数 tau0、v0
    2. 拟合函数
    3. 决定系数 R^2
    4. vs = 0 时的斜率 d(tau)/d(vs) = tau0 / v0
    5. 拟合图 fit_asinh_result.png
    6. 拟合结果 fit_asinh_result.txt
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ============================================================
# 1. 用户可调整区域
# ============================================================

# 数据输入方式：
# "manual"：直接把数据填入下面两个数组
# "file"：从两列数据文件读取
DATA_MODE = "manual"

# 当 DATA_MODE = "file" 时，修改为你的数据文件路径。
# 文件可为 CSV、TXT 或 DAT；前两列分别为 vs 和 tau。
DATA_FILE = "data.csv"

# 当 DATA_MODE = "manual" 时，在这里填入数据。
# 示例：
# VS_DATA = np.array([0.1, 0.2, 0.3, 0.4], dtype=float)
# TAU_DATA = np.array([1.2, 2.1, 2.8, 3.3], dtype=float)
VS_DATA = np.array([], dtype=float)
TAU_DATA = np.array([], dtype=float)

# curve_fit 的初始猜测值，可根据数据量级调整。
# tau0 单位：MPa
# v0 单位：m/s
INITIAL_TAU0 = 1.0
INITIAL_V0 = 1.0

# 参数边界。通常 tau0 > 0、v0 > 0。
# 如需放宽，可以自行修改。
LOWER_BOUNDS = (1.0e-15, 1.0e-15)
UPPER_BOUNDS = (np.inf, np.inf)

# 平滑拟合曲线的数据点数量
SMOOTH_POINT_COUNT = 1000

# 图像与结果文件名称
FIGURE_FILE = "fit_asinh_result.png"
RESULT_FILE = "fit_asinh_result.txt"

# 是否显示图像窗口
SHOW_FIGURE = True


# ============================================================
# 2. 拟合模型
# ============================================================

def asinh_model(vs: np.ndarray, tau0: float, v0: float) -> np.ndarray:
    """
    tau(vs) = tau0 * asinh(vs / v0)
    """
    return tau0 * np.arcsinh(vs / v0)


def load_two_column_data(file_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    从两列数据文件中读取 vs 和 tau。

    优先尝试逗号分隔；若失败，再尝试空格或制表符分隔。
    文件首行可以有表头，程序会自动删除非数值行。
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件：{path.resolve()}")

    data = np.genfromtxt(
        path,
        delimiter=",",
        comments="#",
        dtype=float,
        invalid_raise=False
    )

    if data.ndim == 1:
        data = np.atleast_2d(data)

    # 若逗号读取后不足两列，再尝试任意空白符分隔
    if data.shape[1] < 2:
        data = np.genfromtxt(
            path,
            delimiter=None,
            comments="#",
            dtype=float,
            invalid_raise=False
        )
        data = np.atleast_2d(data)

    if data.shape[1] < 2:
        raise ValueError("数据文件至少需要两列：第1列 vs，第2列 tau。")

    vs = data[:, 0]
    tau = data[:, 1]

    # 删除表头或缺失值产生的 NaN 行
    valid = np.isfinite(vs) & np.isfinite(tau)
    vs = vs[valid]
    tau = tau[valid]

    return vs, tau


def validate_data(vs: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    检查、清理并按速度从小到大排序。
    """
    vs = np.asarray(vs, dtype=float).reshape(-1)
    tau = np.asarray(tau, dtype=float).reshape(-1)

    if vs.size != tau.size:
        raise ValueError("VS_DATA 和 TAU_DATA 的数据个数必须相同。")

    valid = np.isfinite(vs) & np.isfinite(tau)
    vs = vs[valid]
    tau = tau[valid]

    if vs.size < 3:
        raise ValueError("至少需要 3 组有效数据才能进行双参数拟合。")

    if np.allclose(vs, vs[0]):
        raise ValueError("所有速度值相同，无法拟合。")

    order = np.argsort(vs)
    return vs[order], tau[order]


def calculate_r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    计算决定系数 R^2。
    """
    residual_sum = np.sum((y_true - y_pred) ** 2)
    total_sum = np.sum((y_true - np.mean(y_true)) ** 2)

    if np.isclose(total_sum, 0.0):
        return np.nan

    return 1.0 - residual_sum / total_sum


def main() -> None:
    # 读取数据
    if DATA_MODE.lower() == "manual":
        vs, tau = VS_DATA, TAU_DATA
    elif DATA_MODE.lower() == "file":
        vs, tau = load_two_column_data(DATA_FILE)
    else:
        raise ValueError('DATA_MODE 只能设置为 "manual" 或 "file"。')

    vs, tau = validate_data(vs, tau)

    # 非线性最小二乘拟合
    popt, pcov = curve_fit(
        asinh_model,
        vs,
        tau,
        p0=(INITIAL_TAU0, INITIAL_V0),
        bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
        maxfev=100000
    )

    fitted_tau0, fitted_v0 = popt
    parameter_std = np.sqrt(np.diag(pcov))
    tau0_std, v0_std = parameter_std

    # 计算拟合值与 R^2
    tau_fitted_at_data = asinh_model(vs, fitted_tau0, fitted_v0)
    r_squared = calculate_r_squared(tau, tau_fitted_at_data)

    # 模型导数：
    # d(tau)/d(vs) = tau0 / [v0 * sqrt(1 + (vs/v0)^2)]
    # 因此 vs = 0 时：
    # d(tau)/d(vs)|_(vs=0) = tau0 / v0
    slope_at_zero = fitted_tau0 / fitted_v0

    # 构造平滑曲线
    vs_min = float(np.min(vs))
    vs_max = float(np.max(vs))
    vs_span = vs_max - vs_min

    # 两端稍微留出空白；若数据跨过零，则保证曲线包含零点
    plot_min = vs_min - 0.05 * vs_span
    plot_max = vs_max + 0.05 * vs_span
    plot_min = min(plot_min, 0.0)
    plot_max = max(plot_max, 0.0)

    vs_smooth = np.linspace(plot_min, plot_max, SMOOTH_POINT_COUNT)
    tau_smooth = asinh_model(vs_smooth, fitted_tau0, fitted_v0)

    # 输出文本
    function_text = (
        f"tau(vs) = {fitted_tau0:.10g} * asinh("
        f"vs / {fitted_v0:.10g})  MPa"
    )

    normalized_function_text = (
        f"tau / {fitted_tau0:.10g} = asinh("
        f"vs / {fitted_v0:.10g})"
    )

    output_lines = [
        "反双曲正弦拟合结果",
        "=" * 60,
        f"数据点数量 = {vs.size}",
        "",
        f"tau0 = {fitted_tau0:.10g} MPa",
        f"tau0 标准差 = {tau0_std:.10g} MPa",
        f"v0 = {fitted_v0:.10g} m/s",
        f"v0 标准差 = {v0_std:.10g} m/s",
        f"R^2 = {r_squared:.10g}",
        "",
        "拟合函数：",
        function_text,
        "",
        "归一化形式：",
        normalized_function_text,
        "",
        "vs = 0 时的斜率：",
        f"d(tau)/d(vs)|_(vs=0) = tau0/v0 = {slope_at_zero:.10g} MPa/(m/s)",
        f"                         = {slope_at_zero:.10g} MPa·s/m",
    ]

    output_text = "\n".join(output_lines)
    print(output_text)

    Path(RESULT_FILE).write_text(output_text, encoding="utf-8")

    # 绘图
    plt.figure(figsize=(8, 6))
    plt.scatter(vs, tau, s=55, label="Data")
    plt.plot(
        vs_smooth,
        tau_smooth,
        linewidth=2,
        label=(
            r"Fit: $\tau=\tau_0\operatorname{asinh}(v_s/v_0)$"
            + f"\n$R^2={r_squared:.5f}$"
        )
    )

    plt.xlabel(r"Slip velocity $v_s$ (m/s)")
    plt.ylabel(r"Friction shear stress $\tau$ (MPa)")
    plt.title("Asinh fitting of friction shear stress")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_FILE, dpi=300, bbox_inches="tight")

    if SHOW_FIGURE:
        plt.show()
    else:
        plt.close()

    print(f"\n拟合图已保存：{Path(FIGURE_FILE).resolve()}")
    print(f"拟合结果已保存：{Path(RESULT_FILE).resolve()}")


if __name__ == "__main__":
    main()
