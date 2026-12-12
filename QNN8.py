"""
Offline-data Direct-QNN policy iteration for a two-player discrete-time LQ tracking game.

Main change relative to the previous code:
1. A, B1, B2 are used only outside the QNN learner to prepare an offline transition data set,
   compute the model-based benchmark, and evaluate the final closed-loop trajectory.
2. The QNN learner receives only transition samples (X, U1, U2, X_next).
3. Bellman regression and direct QNN policy improvement do not take A, B1, or B2 as inputs.

离线数据版 Direct-QNN 策略迭代：
1. A, B1, B2 只在 QNN 学习器外部用于生成离线数据、计算模型已知基准、最终闭环评估。
2. QNN 学习器只接收 transition samples: (X, U1, U2, X_next)。
3. Bellman 回归和直接策略改进不再把 A, B1, B2 作为输入。
"""

from __future__ import annotations  # EN: Enable postponed type annotations for compatibility. | 中文：启用延迟类型注解以增强兼容性。

import os  # EN: Import OS utilities for paths and directories. | 中文：导入 OS 工具用于路径和文件夹操作。
from dataclasses import dataclass  # EN: Import dataclass for structured configuration. | 中文：导入 dataclass 用于结构化参数配置。
from typing import Dict, Tuple  # EN: Import type hints for dictionaries and tuples. | 中文：导入类型提示用于字典和元组。

import numpy as np  # EN: Import NumPy for numerical matrix computation. | 中文：导入 NumPy 用于数值矩阵计算。
import matplotlib.pyplot as plt  # EN: Import Matplotlib for plotting figures. | 中文：导入 Matplotlib 用于绘图。
from scipy.linalg import solve_discrete_lyapunov  # EN: Import Lyapunov solver for model-based benchmark. | 中文：导入 Lyapunov 方程求解器用于模型已知基准。
from scipy.optimize import minimize  # EN: Import optimizer used for L-BFGS-B training. | 中文：导入优化器用于 L-BFGS-B 训练。


# ============================================================
# 0. Plotting utilities / 绘图工具
# ============================================================

def set_publication_style() -> None:  # EN: Define the function set_publication_style. | 中文：定义函数 set_publication_style。
    """Set journal-style plotting parameters. / 设置论文风格绘图参数。"""
    plt.rcParams.update({  # EN: Configure or call a plotting operation. | 中文：配置或执行绘图操作。
        "font.family": "serif",  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "font.size": 16,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "axes.titlesize": 17,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "axes.labelsize": 18,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "legend.fontsize": 14,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "xtick.labelsize": 15,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "ytick.labelsize": 15,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "lines.linewidth": 2.1,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "lines.markersize": 4.8,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "axes.linewidth": 1.0,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "grid.linewidth": 0.6,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "savefig.dpi": 300,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "figure.dpi": 130,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "pdf.fonttype": 42,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "ps.fonttype": 42,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    })  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。


def save_figure_both(fig: plt.Figure, figure_dir: str, base_name: str) -> None:  # EN: Define the function save_figure_both. | 中文：定义函数 save_figure_both。
    """Save one figure as PDF and PNG. / 将图像保存为 PDF 和 PNG。"""
    os.makedirs(figure_dir, exist_ok=True)  # EN: Create the output directory if it does not exist. | 中文：若输出文件夹不存在则创建它。
    fig.savefig(os.path.join(figure_dir, f"{base_name}.pdf"), bbox_inches="tight")  # EN: Save the current figure to disk. | 中文：将当前图像保存到磁盘。
    fig.savefig(os.path.join(figure_dir, f"{base_name}.png"), dpi=300, bbox_inches="tight")  # EN: Save the current figure to disk. | 中文：将当前图像保存到磁盘。


# ============================================================
# 1. Configuration / 参数配置
# ============================================================

@dataclass  # EN: Mark the following class as a dataclass. | 中文：将下面的类声明为数据类。
class GameConfig:  # EN: Define a configuration class. | 中文：定义参数配置类。
    """Configuration of the tracking LQ game and Direct-QNN training."""

    nx: int = 5                         # EN: State dimension. | 中文：状态维数。
    nu: int = 1                         # EN: Scalar control for each player. | 中文：每个玩家一个标量控制。
    gamma: float = 0.94                 # EN: Discount factor. | 中文：折扣因子。
    M: int = 7                          # EN: Number of quadratic neurons. | 中文：二次神经元数量。
    x1_star: float = 0.1                # EN: Player 1 target. | 中文：玩家 1 目标水平。
    x2_star: float = 0.2                # EN: Player 2 target. | 中文：玩家 2 目标水平。
    control_cost: float = 0.72          # EN: c1=c2. | 中文：控制代价系数。

    num_outer_iter: int = 45            # EN: Policy iterations. | 中文：策略迭代次数。
    num_eval_sweeps: int = 7            # EN: Bellman evaluation sweeps. | 中文：Bellman 评估次数。
    batch_size: int = 9000              # EN: Mini-batch size. | 中文：小批量样本数。
    offline_data_size: int = 120000     # EN: Total offline samples. | 中文：离线样本总数。

    lambda_w: float = 2e-8              # EN: Weight regularization. | 中文：W 正则化。
    lambda_rho: float = 2e-8            # EN: rho regularization. | 中文：rho 正则化。
    rho_lower: float = 1e-7             # EN: lower bound for rho>0. | 中文：rho 正下界。

    ridge: float = 2e-7                 # EN: Ridge in gain update. | 中文：增益更新岭正则。
    gain_step_size: float = 0.48        # EN: Damped gain update. | 中文：阻尼更新系数。
    max_gain_abs: float = 2.0           # EN: Gain clipping. | 中文：增益截断上界。

    max_lbfgs_iter: int = 420           # EN: L-BFGS-B max iterations. | 中文：最大优化迭代次数。
    lbfgs_ftol: float = 1e-12           # EN: L-BFGS-B ftol. | 中文：函数容差。
    lbfgs_gtol: float = 3e-8            # EN: L-BFGS-B gtol. | 中文：梯度容差。

    state_std_main: float = 1.25        # EN: Main state sampling std. | 中文：主要状态采样标准差。
    state_std_wide: float = 2.20        # EN: Wide state sampling std. | 中文：宽范围状态采样标准差。
    behavior_gain_scale: float = 0.18   # EN: Behavior-policy gain scale. | 中文：行为策略增益尺度。
    behavior_noise_std: float = 0.35    # EN: Behavior exploration std. | 中文：行为探索噪声标准差。

    random_seed: int = 23               # EN: Reproducibility seed. | 中文：随机种子。
    early_stop_step_tol: float = 3e-6   # EN: Early stop tolerance. | 中文：早停阈值。
    early_stop_patience: int = 5        # EN: Early stop patience. | 中文：早停耐心值。

    figure_dir: str = "figures_offline_data_direct_qnn"  # EN/中文：输出目录。
    offline_data_file: str = "offline_transition_data_tracking_game.npz"  # EN/中文：离线数据文件名。

    @property  # EN: Define the following method as a read-only property. | 中文：将下面的方法定义为只读属性。
    def nz(self) -> int:  # EN: Define the function nz. | 中文：定义函数 nz。
        """Dimension of z_i=[e_i,u1,u2]. / z_i=[e_i,u1,u2] 的维数。"""
        return self.nx + 2 * self.nu  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


# ============================================================
# 2. Simulation environment and tracking error / 仿真环境和误差变量
# ============================================================

def create_simulation_environment(cfg: GameConfig):  # EN: Define the function create_simulation_environment. | 中文：定义函数 create_simulation_environment。
    """
    Create A, B1, B2 and cost matrices.
    A, B1, B2 are NOT passed into the QNN learner.
    构造仿真环境和代价矩阵。A,B1,B2 不传入 QNN 学习器。
    """
    A = np.array([  # EN: Assign or compute A. | 中文：赋值或计算 A。
        [0.42, 0.20, 0.16, 0.12, 0.10],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        [0.14, 0.39, 0.19, 0.16, 0.12],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        [0.12, 0.18, 0.35, 0.20, 0.15],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        [0.10, 0.14, 0.22, 0.32, 0.22],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        [0.10, 0.14, 0.18, 0.28, 0.30],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    ], dtype=float)  # EN: Assign or compute ], dtype. | 中文：赋值或计算 ], dtype。
    if not np.allclose(A.sum(axis=1), np.ones(cfg.nx), atol=1e-12):  # EN: Check a condition before executing the block. | 中文：判断条件后再执行代码块。
        raise ValueError("A must be row-stochastic so that A*1=1.")  # EN: Raise an error when the required condition is violated. | 中文：当条件不满足时抛出错误。

    B1 = np.zeros((cfg.nx, cfg.nu)); B1[0, 0] = 0.8  # EN: Assign or compute B1. | 中文：赋值或计算 B1。
    B2 = np.zeros((cfg.nx, cfg.nu)); B2[1, 0] = 1.2  # EN: Assign or compute B2. | 中文：赋值或计算 B2。
    Q1 = np.eye(cfg.nx)  # EN: Assign or compute Q1. | 中文：赋值或计算 Q1。
    Q2 = np.eye(cfg.nx)  # EN: Assign or compute Q2. | 中文：赋值或计算 Q2。
    R1 = cfg.control_cost * np.eye(cfg.nu)  # EN: Assign or compute R1. | 中文：赋值或计算 R1。
    R2 = cfg.control_cost * np.eye(cfg.nu)  # EN: Assign or compute R2. | 中文：赋值或计算 R2。
    return A, B1, B2, Q1, Q2, R1, R2  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def tracking_error(X: np.ndarray, x_star: float) -> np.ndarray:  # EN: Define the function tracking_error. | 中文：定义函数 tracking_error。
    """Compute e=x-x_star*1. / 计算 e=x-x_star*1。"""
    return X - x_star  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


# ============================================================
# 3. Offline transition data / 离线转移数据
# ============================================================

def generate_offline_transition_data(A, B1, B2, cfg: GameConfig, rng: np.random.Generator) -> Dict[str, np.ndarray]:  # EN: Define the function generate_offline_transition_data. | 中文：定义函数 generate_offline_transition_data。
    """
    Generate offline transition samples D={(x,u1,u2,x_next)}.
    This function may use A,B1,B2, but it is outside the QNN learner.
    生成离线转移样本。该函数可使用 A,B1,B2，但它在 QNN 学习器外部。
    """
    N, nx = cfg.offline_data_size, cfg.nx  # EN: Assign or compute N, nx. | 中文：赋值或计算 N, nx。
    center = 0.5 * (cfg.x1_star + cfg.x2_star)  # EN: Assign or compute center. | 中文：赋值或计算 center。

    n_main = int(0.75 * N)  # EN: Assign or compute n_main. | 中文：赋值或计算 n_main。
    X_main = rng.normal(loc=center, scale=cfg.state_std_main, size=(n_main, nx))  # EN: Assign or compute X_main. | 中文：赋值或计算 X_main。
    X_wide = rng.normal(loc=center, scale=cfg.state_std_wide, size=(N - n_main, nx))  # EN: Assign or compute X_wide. | 中文：赋值或计算 X_wide。
    X = np.vstack([X_main, X_wide])  # EN: Assign or compute X. | 中文：赋值或计算 X。
    rng.shuffle(X, axis=0)  # EN: Use the random generator for reproducible sampling. | 中文：使用随机数生成器进行可复现实验采样。

    K1_beh = cfg.behavior_gain_scale * rng.normal(size=(cfg.nu, cfg.nx))  # EN: Assign or compute K1_beh. | 中文：赋值或计算 K1_beh。
    K2_beh = cfg.behavior_gain_scale * rng.normal(size=(cfg.nu, cfg.nx))  # EN: Assign or compute K2_beh. | 中文：赋值或计算 K2_beh。

    E1 = tracking_error(X, cfg.x1_star)  # EN: Assign or compute E1. | 中文：赋值或计算 E1。
    E2 = tracking_error(X, cfg.x2_star)  # EN: Assign or compute E2. | 中文：赋值或计算 E2。
    U1 = -(E1 @ K1_beh.T) + rng.normal(0.0, cfg.behavior_noise_std, size=(N, cfg.nu))  # EN: Assign or compute U1. | 中文：赋值或计算 U1。
    U2 = -(E2 @ K2_beh.T) + rng.normal(0.0, cfg.behavior_noise_std, size=(N, cfg.nu))  # EN: Assign or compute U2. | 中文：赋值或计算 U2。

    X_next = X @ A.T + U1 @ B1.T + U2 @ B2.T  # EN: Assign or compute X_next. | 中文：赋值或计算 X_next。
    return {"X": X, "U1": U1, "U2": U2, "X_next": X_next}  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def sample_offline_minibatch(offline_data: Dict[str, np.ndarray], cfg: GameConfig, rng: np.random.Generator):  # EN: Define the function sample_offline_minibatch. | 中文：定义函数 sample_offline_minibatch。
    """Sample a minibatch from offline data without using A,B. / 从离线数据中采样，不使用 A,B。"""
    N_all = offline_data["X"].shape[0]  # EN: Assign or compute N_all. | 中文：赋值或计算 N_all。
    idx = rng.choice(N_all, size=cfg.batch_size, replace=False)  # EN: Assign or compute idx. | 中文：赋值或计算 idx。
    return offline_data["X"][idx], offline_data["U1"][idx], offline_data["U2"][idx], offline_data["X_next"][idx]  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def prepare_qnn_batch_from_transition_data(X, U1, U2, X_next, K1, K2, cfg: GameConfig):  # EN: Define the function prepare_qnn_batch_from_transition_data. | 中文：定义函数 prepare_qnn_batch_from_transition_data。
    """
    Prepare QNN training arrays from transition data only.
    No A,B1,B2 appear here.
    仅由 transition data 构造 QNN 训练数组；这里不出现 A,B1,B2。
    """
    E1 = tracking_error(X, cfg.x1_star)  # EN: Assign or compute E1. | 中文：赋值或计算 E1。
    E2 = tracking_error(X, cfg.x2_star)  # EN: Assign or compute E2. | 中文：赋值或计算 E2。
    E1_next = tracking_error(X_next, cfg.x1_star)  # EN: Assign or compute E1_next. | 中文：赋值或计算 E1_next。
    E2_next = tracking_error(X_next, cfg.x2_star)  # EN: Assign or compute E2_next. | 中文：赋值或计算 E2_next。

    U1_next = -(E1_next @ K1.T)  # EN: Assign or compute U1_next. | 中文：赋值或计算 U1_next。
    U2_next = -(E2_next @ K2.T)  # EN: Assign or compute U2_next. | 中文：赋值或计算 U2_next。

    Z1 = np.hstack([E1, U1, U2])  # EN: Assign or compute Z1. | 中文：赋值或计算 Z1。
    Z2 = np.hstack([E2, U1, U2])  # EN: Assign or compute Z2. | 中文：赋值或计算 Z2。
    Z1_next = np.hstack([E1_next, U1_next, U2_next])  # EN: Assign or compute Z1_next. | 中文：赋值或计算 Z1_next。
    Z2_next = np.hstack([E2_next, U1_next, U2_next])  # EN: Assign or compute Z2_next. | 中文：赋值或计算 Z2_next。
    return E1, E2, Z1, Z2, Z1_next, Z2_next  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


# ============================================================
# 4. QNN utilities / QNN 工具
# ============================================================

def initialize_qnn_params(cfg: GameConfig, rng: np.random.Generator) -> Dict[str, np.ndarray]:  # EN: Define the function initialize_qnn_params. | 中文：定义函数 initialize_qnn_params。
    """Initialize theta={W,rho,beta}. / 初始化 theta={W,rho,beta}。"""
    W = np.eye(cfg.M, cfg.nz)  # EN: Assign or compute W. | 中文：赋值或计算 W。
    W += 0.04 * rng.standard_normal((cfg.M, cfg.nz))  # EN: Assign or compute W +. | 中文：赋值或计算 W +。
    W[:, cfg.nx:cfg.nx + 2 * cfg.nu] += 0.10 * rng.standard_normal((cfg.M, 2 * cfg.nu))  # EN: Assign or compute W[:, cfg.nx:cfg.nx + 2 * cfg.nu] +. | 中文：赋值或计算 W[:, cfg.nx:cfg.nx + 2 * cfg.nu] +。
    rho = 0.95 + 0.10 * rng.random(cfg.M)  # EN: Assign or compute rho. | 中文：赋值或计算 rho。
    beta = np.array([0.0], dtype=float)  # EN: Assign or compute beta. | 中文：赋值或计算 beta。
    return {"W": W, "rho": rho, "beta": beta}  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def pack_params(params: Dict[str, np.ndarray]) -> np.ndarray:  # EN: Define the function pack_params. | 中文：定义函数 pack_params。
    """Pack W,rho,beta into one vector. / 打包参数。"""
    return np.concatenate([params["W"].ravel(), params["rho"].ravel(), params["beta"].ravel()])  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def unpack_params(vec: np.ndarray, cfg: GameConfig) -> Dict[str, np.ndarray]:  # EN: Define the function unpack_params. | 中文：定义函数 unpack_params。
    """Unpack optimizer vector. / 解包优化变量。"""
    num_W = cfg.M * cfg.nz  # EN: Assign or compute num_W. | 中文：赋值或计算 num_W。
    W = vec[:num_W].reshape(cfg.M, cfg.nz)  # EN: Assign or compute W. | 中文：赋值或计算 W。
    rho = vec[num_W:num_W + cfg.M]  # EN: Assign or compute rho. | 中文：赋值或计算 rho。
    beta = np.array([vec[num_W + cfg.M]], dtype=float)  # EN: Assign or compute beta. | 中文：赋值或计算 beta。
    return {"W": W, "rho": rho, "beta": beta}  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def qnn_value(z: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:  # EN: Define the function qnn_value. | 中文：定义函数 qnn_value。
    """Evaluate Q_hat(z). / 计算 QNN 输出。"""
    z_2d = np.atleast_2d(z)  # EN: Assign or compute z_2d. | 中文：赋值或计算 z_2d。
    F = z_2d @ params["W"].T  # EN: Assign or compute F. | 中文：赋值或计算 F。
    values = (F ** 2) @ params["rho"] + float(params["beta"][0])  # EN: Assign or compute values. | 中文：赋值或计算 values。
    if np.ndim(z) == 1:  # EN: Check a condition before executing the block. | 中文：判断条件后再执行代码块。
        return np.asarray(values[0])  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。
    return values  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def split_w(W: np.ndarray, cfg: GameConfig):  # EN: Define the function split_w. | 中文：定义函数 split_w。
    """Split W into error, u1, u2 blocks. / 将 W 分为误差、u1、u2 三部分。"""
    nx, nu = cfg.nx, cfg.nu  # EN: Assign or compute nx, nu. | 中文：赋值或计算 nx, nu。
    We = W[:, :nx]  # EN: Assign or compute We. | 中文：赋值或计算 We。
    Wu1 = W[:, nx:nx + nu]  # EN: Assign or compute Wu1. | 中文：赋值或计算 Wu1。
    Wu2 = W[:, nx + nu:nx + 2 * nu]  # EN: Assign or compute Wu2. | 中文：赋值或计算 Wu2。
    return We, Wu1, Wu2  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


# ============================================================
# 5. Model-based benchmark / 模型已知基准
# ============================================================

def model_based_nash_benchmark(A, B1, B2, Q1, Q2, R1, R2, gamma, max_iter=3000, tol=1e-13):  # EN: Define the function model_based_nash_benchmark. | 中文：定义函数 model_based_nash_benchmark。
    """Compute model-based benchmark using A,B. / 使用 A,B 计算模型已知基准。"""
    nu, nx = B1.shape[1], A.shape[0]  # EN: Assign or compute nu, nx. | 中文：赋值或计算 nu, nx。
    K1 = np.zeros((nu, nx)); K2 = np.zeros((nu, nx))  # EN: Assign or compute K1. | 中文：赋值或计算 K1。
    K1[0, 0] = 0.03; K2[0, 1] = 0.03  # EN: Assign or compute K1[0, 0]. | 中文：赋值或计算 K1[0, 0]。
    for _ in range(max_iter):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        Acl = A - B1 @ K1 - B2 @ K2  # EN: Assign or compute Acl. | 中文：赋值或计算 Acl。
        P1 = solve_discrete_lyapunov(np.sqrt(gamma) * Acl.T, Q1 + K1.T @ R1 @ K1)  # EN: Solve a discounted Lyapunov equation for the model-based method. | 中文：为模型已知方法求解折扣 Lyapunov 方程。
        P2 = solve_discrete_lyapunov(np.sqrt(gamma) * Acl.T, Q2 + K2.T @ R2 @ K2)  # EN: Solve a discounted Lyapunov equation for the model-based method. | 中文：为模型已知方法求解折扣 Lyapunov 方程。
        K1_new = np.linalg.solve(R1 + gamma * B1.T @ P1 @ B1, gamma * B1.T @ P1 @ (A - B2 @ K2))  # EN: Solve a linear system to update the gain. | 中文：求解线性方程以更新增益。
        K2_new = np.linalg.solve(R2 + gamma * B2.T @ P2 @ B2, gamma * B2.T @ P2 @ (A - B1 @ K1))  # EN: Solve a linear system to update the gain. | 中文：求解线性方程以更新增益。
        err = np.linalg.norm(K1_new - K1, ord="fro") + np.linalg.norm(K2_new - K2, ord="fro")  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。
        K1, K2 = K1_new, K2_new  # EN: Assign or compute K1, K2. | 中文：赋值或计算 K1, K2。
        if err < tol:  # EN: Check a condition before executing the block. | 中文：判断条件后再执行代码块。
            break  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    return K1, K2  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def run_model_based_policy_iteration_history(A, B1, B2, Q1, Q2, R1, R2, gamma, K1_init, K2_init, K1_star, K2_star, max_iter, tol=1e-13):  # EN: Define the function run_model_based_policy_iteration_history. | 中文：定义函数 run_model_based_policy_iteration_history。
    """Record model-based PI history for plotting. / 记录模型已知方法历史曲线。"""
    K1 = K1_init.copy(); K2 = K2_init.copy()  # EN: Assign or compute K1. | 中文：赋值或计算 K1。
    K1_hist = [K1.copy()]; K2_hist = [K2.copy()]  # EN: Assign or compute K1_hist. | 中文：赋值或计算 K1_hist。
    error_hist = [np.linalg.norm(K1 - K1_star, ord="fro") + np.linalg.norm(K2 - K2_star, ord="fro")]  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。
    for _ in range(max_iter):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        Acl = A - B1 @ K1 - B2 @ K2  # EN: Assign or compute Acl. | 中文：赋值或计算 Acl。
        P1 = solve_discrete_lyapunov(np.sqrt(gamma) * Acl.T, Q1 + K1.T @ R1 @ K1)  # EN: Solve a discounted Lyapunov equation for the model-based method. | 中文：为模型已知方法求解折扣 Lyapunov 方程。
        P2 = solve_discrete_lyapunov(np.sqrt(gamma) * Acl.T, Q2 + K2.T @ R2 @ K2)  # EN: Solve a discounted Lyapunov equation for the model-based method. | 中文：为模型已知方法求解折扣 Lyapunov 方程。
        K1_new = np.linalg.solve(R1 + gamma * B1.T @ P1 @ B1, gamma * B1.T @ P1 @ (A - B2 @ K2))  # EN: Solve a linear system to update the gain. | 中文：求解线性方程以更新增益。
        K2_new = np.linalg.solve(R2 + gamma * B2.T @ P2 @ B2, gamma * B2.T @ P2 @ (A - B1 @ K1))  # EN: Solve a linear system to update the gain. | 中文：求解线性方程以更新增益。
        step_error = np.linalg.norm(K1_new - K1, ord="fro") + np.linalg.norm(K2_new - K2, ord="fro")  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。
        K1, K2 = K1_new, K2_new  # EN: Assign or compute K1, K2. | 中文：赋值或计算 K1, K2。
        K1_hist.append(K1.copy()); K2_hist.append(K2.copy())  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        error_hist.append(np.linalg.norm(K1 - K1_star, ord="fro") + np.linalg.norm(K2 - K2_star, ord="fro"))  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。
        if step_error < tol:  # EN: Check a condition before executing the block. | 中文：判断条件后再执行代码块。
            break  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    return np.asarray(K1_hist)[:, 0, :], np.asarray(K2_hist)[:, 0, :], np.asarray(error_hist)  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


# ============================================================
# 6. QNN Bellman evaluation and direct policy improvement / QNN 评估与改进
# ============================================================

def immediate_cost(E, U, Q, R):  # EN: Define the function immediate_cost. | 中文：定义函数 immediate_cost。
    """Compute e^T Q e + u^T R u. / 计算即时成本。"""
    return np.einsum("bi,ij,bj->b", E, Q, E, optimize=True) + np.einsum("bi,ij,bj->b", U, R, U, optimize=True)  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def bellman_objective_and_grad(vec, target, Z, cfg: GameConfig):  # EN: Define the function bellman_objective_and_grad. | 中文：定义函数 bellman_objective_and_grad。
    """Bellman loss and analytic gradient. / Bellman 损失及解析梯度。"""
    params = unpack_params(vec, cfg)  # EN: Assign or compute params. | 中文：赋值或计算 params。
    W, rho, beta = params["W"], params["rho"], float(params["beta"][0])  # EN: Assign or compute W, rho, beta. | 中文：赋值或计算 W, rho, beta。
    N = Z.shape[0]  # EN: Assign or compute N. | 中文：赋值或计算 N。
    F = Z @ W.T  # EN: Assign or compute F. | 中文：赋值或计算 F。
    pred = (F ** 2) @ rho + beta  # EN: Assign or compute pred. | 中文：赋值或计算 pred。
    residual = pred - target  # EN: Assign or compute residual. | 中文：赋值或计算 residual。
    obj = float(np.mean(residual ** 2) + cfg.lambda_w * np.sum(W ** 2) + cfg.lambda_rho * np.sum(rho ** 2))  # EN: Assign or compute obj. | 中文：赋值或计算 obj。
    grad_W = (4.0 / N) * ((residual[:, None] * F) * rho[None, :]).T @ Z + 2.0 * cfg.lambda_w * W  # EN: Assign or compute grad_W. | 中文：赋值或计算 grad_W。
    grad_rho = (2.0 / N) * ((F ** 2).T @ residual) + 2.0 * cfg.lambda_rho * rho  # EN: Assign or compute grad_rho. | 中文：赋值或计算 grad_rho。
    grad_beta = np.array([2.0 * np.mean(residual)])  # EN: Assign or compute grad_beta. | 中文：赋值或计算 grad_beta。
    return obj, np.concatenate([grad_W.ravel(), grad_rho.ravel(), grad_beta])  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def train_qnn_one_player(params_old, Z, Z_next, E_i, U_i, Q_i, R_i, cfg: GameConfig):  # EN: Define the function train_qnn_one_player. | 中文：定义函数 train_qnn_one_player。
    """One player's QNN Bellman evaluation. No A,B used. / 单个玩家 QNN 评估，不使用 A,B。"""
    target = immediate_cost(E_i, U_i, Q_i, R_i) + cfg.gamma * qnn_value(Z_next, params_old)  # EN: Assign or compute target. | 中文：赋值或计算 target。
    x0 = pack_params(params_old)  # EN: Assign or compute x0. | 中文：赋值或计算 x0。
    num_W = cfg.M * cfg.nz  # EN: Assign or compute num_W. | 中文：赋值或计算 num_W。
    bounds = [(None, None)] * num_W + [(cfg.rho_lower, None)] * cfg.M + [(None, None)]  # EN: Set variable bounds, including the positive lower bound for rho. | 中文：设置变量边界，包括 rho 的正下界。
    result = minimize(  # EN: Start L-BFGS-B optimization for QNN Bellman fitting. | 中文：启动 L-BFGS-B 优化以拟合 QNN Bellman 目标。
        fun=lambda v: bellman_objective_and_grad(v, target, Z, cfg),  # EN: Assign or compute fun. | 中文：赋值或计算 fun。
        x0=x0,  # EN: Assign or compute x0. | 中文：赋值或计算 x0。
        method="L-BFGS-B",  # EN: Assign or compute method. | 中文：赋值或计算 method。
        jac=True,  # EN: Assign or compute jac. | 中文：赋值或计算 jac。
        bounds=bounds,  # EN: Set variable bounds, including the positive lower bound for rho. | 中文：设置变量边界，包括 rho 的正下界。
        options={"maxiter": cfg.max_lbfgs_iter, "ftol": cfg.lbfgs_ftol, "gtol": cfg.lbfgs_gtol, "maxls": 80},  # EN: Assign or compute options. | 中文：赋值或计算 options。
    )  # EN: Close the current expression or block. | 中文：结束当前表达式或代码块。
    params_new = unpack_params(result.x, cfg)  # EN: Assign or compute params_new. | 中文：赋值或计算 params_new。
    bellman_mse = np.mean((qnn_value(Z, params_new) - target) ** 2)  # EN: Assign or compute bellman_mse. | 中文：赋值或计算 bellman_mse。
    return params_new, float(bellman_mse)  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def safe_solve(S, T, ridge):  # EN: Define the function safe_solve. | 中文：定义函数 safe_solve。
    """Solve S K=T with safety ridge if needed. / 安全求解线性方程。"""
    cond = np.linalg.cond(S)  # EN: Assign or compute cond. | 中文：赋值或计算 cond。
    if not np.isfinite(cond) or cond > 1e9:  # EN: Check a condition before executing the block. | 中文：判断条件后再执行代码块。
        S = S + 100.0 * ridge * np.eye(S.shape[0])  # EN: Assign or compute S. | 中文：赋值或计算 S。
    return np.linalg.solve(S, T)  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


def update_K_direct_from_qnn_params(params1, params2, K1_old, K2_old, cfg: GameConfig):  # EN: Define the function update_K_direct_from_qnn_params. | 中文：定义函数 update_K_direct_from_qnn_params。
    """Direct gain update from QNN parameters. No A,B used. / 由 QNN 参数直接更新 K，不使用 A,B。"""
    nu = cfg.nu  # EN: Assign or compute nu. | 中文：赋值或计算 nu。
    W1e, W1u1, W1u2 = split_w(params1["W"], cfg)  # EN: Assign or compute W1e, W1u1, W1u2. | 中文：赋值或计算 W1e, W1u1, W1u2。
    W2e, W2u1, W2u2 = split_w(params2["W"], cfg)  # EN: Assign or compute W2e, W2u1, W2u2. | 中文：赋值或计算 W2e, W2u1, W2u2。
    rho1, rho2 = params1["rho"], params2["rho"]  # EN: Assign or compute rho1, rho2. | 中文：赋值或计算 rho1, rho2。

    row_term1 = W1e - W1u2 @ K2_old  # EN: Assign or compute row_term1. | 中文：赋值或计算 row_term1。
    S1 = (W1u1.T * rho1) @ W1u1 + cfg.ridge * np.eye(nu)  # EN: Assign or compute S1. | 中文：赋值或计算 S1。
    T1 = (W1u1.T * rho1) @ row_term1  # EN: Assign or compute T1. | 中文：赋值或计算 T1。

    row_term2 = W2e - W2u1 @ K1_old  # EN: Assign or compute row_term2. | 中文：赋值或计算 row_term2。
    S2 = (W2u2.T * rho2) @ W2u2 + cfg.ridge * np.eye(nu)  # EN: Assign or compute S2. | 中文：赋值或计算 S2。
    T2 = (W2u2.T * rho2) @ row_term2  # EN: Assign or compute T2. | 中文：赋值或计算 T2。

    K1_direct = safe_solve(S1, T1, cfg.ridge)  # EN: Assign or compute K1_direct. | 中文：赋值或计算 K1_direct。
    K2_direct = safe_solve(S2, T2, cfg.ridge)  # EN: Assign or compute K2_direct. | 中文：赋值或计算 K2_direct。
    K1_new = (1.0 - cfg.gain_step_size) * K1_old + cfg.gain_step_size * K1_direct  # EN: Assign or compute K1_new. | 中文：赋值或计算 K1_new。
    K2_new = (1.0 - cfg.gain_step_size) * K2_old + cfg.gain_step_size * K2_direct  # EN: Assign or compute K2_new. | 中文：赋值或计算 K2_new。
    return np.clip(K1_new, -cfg.max_gain_abs, cfg.max_gain_abs), np.clip(K2_new, -cfg.max_gain_abs, cfg.max_gain_abs)  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。


# ============================================================
# 7. Experiment runner / 实验运行
# ============================================================

def run_offline_data_direct_qnn_experiment(cfg: GameConfig):  # EN: Define the function run_offline_data_direct_qnn_experiment. | 中文：定义函数 run_offline_data_direct_qnn_experiment。
    """Run offline-data Direct-QNN experiment. / 运行离线数据 Direct-QNN 实验。"""
    os.makedirs(cfg.figure_dir, exist_ok=True)  # EN: Create the output directory if it does not exist. | 中文：若输出文件夹不存在则创建它。
    rng = np.random.default_rng(cfg.random_seed)  # EN: Use the random generator for reproducible sampling. | 中文：使用随机数生成器进行可复现实验采样。

    # Environment and benchmark outside learner / 学习器外部的环境与基准
    A, B1, B2, Q1, Q2, R1, R2 = create_simulation_environment(cfg)  # EN: Assign or compute A, B1, B2, Q1, Q2, R1, R2. | 中文：赋值或计算 A, B1, B2, Q1, Q2, R1, R2。

    # Prepare offline data before learning / 学习前准备离线数据
    offline_data = generate_offline_transition_data(A, B1, B2, cfg, rng)  # EN: Assign or compute offline_data. | 中文：赋值或计算 offline_data。
    np.savez(os.path.join(cfg.figure_dir, cfg.offline_data_file), **offline_data)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。

    # Model-based benchmark / 模型已知基准
    K1_mb, K2_mb = model_based_nash_benchmark(A, B1, B2, Q1, Q2, R1, R2, cfg.gamma)  # EN: Assign or compute K1_mb, K2_mb. | 中文：赋值或计算 K1_mb, K2_mb。

    # Initial QNN gains / QNN 初始增益
    K1 = np.zeros((cfg.nu, cfg.nx)); K1[0, 0] = 0.01  # EN: Assign or compute K1. | 中文：赋值或计算 K1。
    K2 = np.zeros((cfg.nu, cfg.nx)); K2[0, 1] = 0.01  # EN: Assign or compute K2. | 中文：赋值或计算 K2。

    K1_model_hist, K2_model_hist, gain_error_model_hist = run_model_based_policy_iteration_history(  # EN: Assign or compute K1_model_hist, K2_model_hist, gain_error_model_hist. | 中文：赋值或计算 K1_model_hist, K2_model_hist, gain_error_model_hist。
        A, B1, B2, Q1, Q2, R1, R2, cfg.gamma, K1, K2, K1_mb, K2_mb, cfg.num_outer_iter  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    )  # EN: Close the current expression or block. | 中文：结束当前表达式或代码块。

    theta1 = initialize_qnn_params(cfg, rng)  # EN: Assign or compute theta1. | 中文：赋值或计算 theta1。
    theta2 = initialize_qnn_params(cfg, rng)  # EN: Assign or compute theta2. | 中文：赋值或计算 theta2。

    K1_hist = [K1.copy()]; K2_hist = [K2.copy()]  # EN: Assign or compute K1_hist. | 中文：赋值或计算 K1_hist。
    gain_error_hist = [np.linalg.norm(K1 - K1_mb, ord="fro") + np.linalg.norm(K2 - K2_mb, ord="fro")]  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。
    step_error_hist, bellman1_hist, bellman2_hist = [], [], []  # EN: Assign or compute step_error_hist, bellman1_hist, bellman2_hist. | 中文：赋值或计算 step_error_hist, bellman1_hist, bellman2_hist。
    rho1_hist, rho2_hist = [theta1["rho"].copy()], [theta2["rho"].copy()]  # EN: Assign or compute rho1_hist, rho2_hist. | 中文：赋值或计算 rho1_hist, rho2_hist。
    W1_norm_hist, W2_norm_hist = [np.linalg.norm(theta1["W"], axis=1)], [np.linalg.norm(theta2["W"], axis=1)]  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。

    stale_count = 0  # EN: Assign or compute stale_count. | 中文：赋值或计算 stale_count。
    for j in range(cfg.num_outer_iter):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        # Learner uses only offline transition data / 学习器只使用离线 transition data
        X, U1, U2, X_next = sample_offline_minibatch(offline_data, cfg, rng)  # EN: Assign or compute X, U1, U2, X_next. | 中文：赋值或计算 X, U1, U2, X_next。
        E1_state, E2_state, Z1, Z2, Z1_next, Z2_next = prepare_qnn_batch_from_transition_data(  # EN: Assign or compute E1_state, E2_state, Z1, Z2, Z1_next, Z2_next. | 中文：赋值或计算 E1_state, E2_state, Z1, Z2, Z1_next, Z2_next。
            X, U1, U2, X_next, K1, K2, cfg  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        )  # EN: Close the current expression or block. | 中文：结束当前表达式或代码块。

        bellman1, bellman2 = np.nan, np.nan  # EN: Assign or compute bellman1, bellman2. | 中文：赋值或计算 bellman1, bellman2。
        for _ in range(cfg.num_eval_sweeps):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
            theta1, bellman1 = train_qnn_one_player(theta1, Z1, Z1_next, E1_state, U1, Q1, R1, cfg)  # EN: Assign or compute theta1, bellman1. | 中文：赋值或计算 theta1, bellman1。
            theta2, bellman2 = train_qnn_one_player(theta2, Z2, Z2_next, E2_state, U2, Q2, R2, cfg)  # EN: Assign or compute theta2, bellman2. | 中文：赋值或计算 theta2, bellman2。

        K1_old, K2_old = K1.copy(), K2.copy()  # EN: Assign or compute K1_old, K2_old. | 中文：赋值或计算 K1_old, K2_old。
        K1, K2 = update_K_direct_from_qnn_params(theta1, theta2, K1, K2, cfg)  # EN: Assign or compute K1, K2. | 中文：赋值或计算 K1, K2。

        step_error = np.linalg.norm(K1 - K1_old, ord="fro") + np.linalg.norm(K2 - K2_old, ord="fro")  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。
        gain_error = np.linalg.norm(K1 - K1_mb, ord="fro") + np.linalg.norm(K2 - K2_mb, ord="fro")  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。
        K1_hist.append(K1.copy()); K2_hist.append(K2.copy())  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        gain_error_hist.append(gain_error); step_error_hist.append(step_error)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        bellman1_hist.append(bellman1); bellman2_hist.append(bellman2)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        rho1_hist.append(theta1["rho"].copy()); rho2_hist.append(theta2["rho"].copy())  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        W1_norm_hist.append(np.linalg.norm(theta1["W"], axis=1)); W2_norm_hist.append(np.linalg.norm(theta2["W"], axis=1))  # EN: Compute a norm used as an error or size measure. | 中文：计算范数作为误差或大小度量。

        print(f"Iter {j+1:02d}: gain_error={gain_error:.4e}, step_error={step_error:.4e}, Bellman_P1={bellman1:.4e}, Bellman_P2={bellman2:.4e}")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
        if step_error < cfg.early_stop_step_tol:  # EN: Check a condition before executing the block. | 中文：判断条件后再执行代码块。
            stale_count += 1  # EN: Assign or compute stale_count +. | 中文：赋值或计算 stale_count +。
            if stale_count >= cfg.early_stop_patience:  # EN: Check a condition before executing the block. | 中文：判断条件后再执行代码块。
                print(f"Early stopping at iteration {j+1}.")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
                break  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        else:  # EN: Execute this branch when the previous condition is false. | 中文：当前面条件不成立时执行此分支。
            stale_count = 0  # EN: Assign or compute stale_count. | 中文：赋值或计算 stale_count。

    spectral_radius = max(abs(np.linalg.eigvals(A - B1 @ K1 - B2 @ K2)))  # EN: Compute eigenvalues for closed-loop stability checking. | 中文：计算特征值用于闭环稳定性检查。
    return {  # EN: Return the computed result to the caller. | 中文：将计算结果返回给调用者。
        "A": A, "B1": B1, "B2": B2, "Q1": Q1, "Q2": Q2, "R1": R1, "R2": R2,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "K1_final": K1, "K2_final": K2, "K1_mb": K1_mb, "K2_mb": K2_mb,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "K1_hist": np.asarray(K1_hist)[:, 0, :], "K2_hist": np.asarray(K2_hist)[:, 0, :],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "K1_model_hist": K1_model_hist, "K2_model_hist": K2_model_hist,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "gain_error_model_hist": gain_error_model_hist,  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "theta1_final_W": theta1["W"], "theta2_final_W": theta2["W"],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "theta1_final_rho": theta1["rho"], "theta2_final_rho": theta2["rho"],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "theta1_final_beta": theta1["beta"], "theta2_final_beta": theta2["beta"],  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "rho1_hist": np.asarray(rho1_hist), "rho2_hist": np.asarray(rho2_hist),  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "W1_norm_hist": np.asarray(W1_norm_hist), "W2_norm_hist": np.asarray(W2_norm_hist),  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "gain_error_hist": np.asarray(gain_error_hist), "step_error_hist": np.asarray(step_error_hist),  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "bellman1_hist": np.asarray(bellman1_hist), "bellman2_hist": np.asarray(bellman2_hist),  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
        "spectral_radius": np.array([spectral_radius]),  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    }  # EN: Close the current expression or block. | 中文：结束当前表达式或代码块。


# ============================================================
# 8. Figures / 图像输出
# ============================================================

def plot_gain_convergence(results, cfg: GameConfig) -> None:  # EN: Define the function plot_gain_convergence. | 中文：定义函数 plot_gain_convergence。
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]  # EN: Assign or compute colors. | 中文：赋值或计算 colors。
    for player in [1, 2]:  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        K_hist, K_star = results[f"K{player}_hist"], results[f"K{player}_mb"][0, :]  # EN: Assign or compute K_hist, K_star. | 中文：赋值或计算 K_hist, K_star。
        iters = np.arange(K_hist.shape[0])  # EN: Assign or compute iters. | 中文：赋值或计算 iters。
        fig, ax = plt.subplots(figsize=(8.8, 5.2))  # EN: Assign or compute fig, ax. | 中文：赋值或计算 fig, ax。
        for idx in range(cfg.nx):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
            ax.plot(iters, K_hist[:, idx], color=colors[idx], marker="o", markevery=max(1, len(iters)//10), label=rf"$K_{{{player},{idx+1}}}^{{(j)}}$")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
            ax.axhline(K_star[idx], color=colors[idx], linestyle="--", linewidth=1.3, alpha=0.9)  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        ax.set_xlabel(r"Policy iteration $j$"); ax.set_ylabel("Gain value")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        ax.set_title(rf"Convergence of Player {player} tracking-error feedback gains")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        ax.grid(True, alpha=0.3); ax.legend(ncol=2, frameon=True)  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        fig.tight_layout(); save_figure_both(fig, cfg.figure_dir, f"player{player}_gain_convergence_tracking_error_qnn"); plt.close(fig)  # EN: Adjust or save the generated figure. | 中文：调整或保存生成的图像。


def plot_component_comparison(results, cfg: GameConfig) -> None:  # EN: Define the function plot_component_comparison. | 中文：定义函数 plot_component_comparison。
    for player, color, marker in [(1, "#2f5aa8", "o"), (2, "#b44441", "s")]:  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        K_qnn, K_star = results[f"K{player}_hist"], results[f"K{player}_mb"][0, :]  # EN: Assign or compute K_qnn, K_star. | 中文：赋值或计算 K_qnn, K_star。
        iters = np.arange(K_qnn.shape[0])  # EN: Assign or compute iters. | 中文：赋值或计算 iters。
        fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.6)); axes = axes.ravel()  # EN: Assign or compute fig, axes. | 中文：赋值或计算 fig, axes。
        for idx in range(cfg.nx):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
            ax = axes[idx]  # EN: Assign or compute ax. | 中文：赋值或计算 ax。
            ax.plot(iters, K_qnn[:, idx], color=color, marker=marker, linewidth=1.8, markersize=4.0, label="QNN" if idx == 0 else None)  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
            ax.axhline(K_star[idx], color="#6c757d", linestyle="--", linewidth=1.4, label="Model based" if idx == 0 else None)  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
            ymin, ymax = min(float(np.min(K_qnn[:, idx])), float(K_star[idx])), max(float(np.max(K_qnn[:, idx])), float(K_star[idx]))  # EN: Assign or compute ymin, ymax. | 中文：赋值或计算 ymin, ymax。
            pad = max(0.015, 0.08 * (ymax - ymin + 1e-12)); ax.set_ylim(ymin - pad, ymax + pad)  # EN: Assign or compute pad. | 中文：赋值或计算 pad。
            ax.set_title(rf"$K_{{{player},{idx+1}}}^{{(j)}}$"); ax.set_xlabel(r"Iteration $j$"); ax.set_ylabel("Gain value")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
            ax.grid(True, alpha=0.25)  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
            if idx == 0: ax.legend(frameon=True, fontsize=14)  # EN: Check a condition before executing the block. | 中文：判断条件后再执行代码块。
        axes[-1].axis("off"); fig.suptitle(f"Convergence of Player {player} tracking-error feedback gains", y=0.98)  # EN: Configure subplot axes. | 中文：配置子图坐标轴。
        fig.tight_layout(rect=[0.03, 0.03, 0.98, 0.96]); save_figure_both(fig, cfg.figure_dir, f"player{player}_tracking_error_gain_panels"); plt.close(fig)  # EN: Adjust or save the generated figure. | 中文：调整或保存生成的图像。


def plot_rho_evolution(results, cfg: GameConfig) -> None:  # EN: Define the function plot_rho_evolution. | 中文：定义函数 plot_rho_evolution。
    for player in [1, 2]:  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        rho_hist = results[f"rho{player}_hist"]  # EN: Assign or compute rho_hist. | 中文：赋值或计算 rho_hist。
        fig, ax = plt.subplots(figsize=(8.8, 5.2))  # EN: Assign or compute fig, ax. | 中文：赋值或计算 fig, ax。
        for m in range(cfg.M):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
            ax.plot(rho_hist[:, m], marker="o", markevery=max(1, rho_hist.shape[0]//10), label=rf"$\rho_{{{player},{m+1}}}$")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        ax.set_xlabel(r"Policy iteration $j$"); ax.set_ylabel(rf"$\rho_{{{player},m}}$")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        ax.set_title(rf"Evolution of Player {player} QNN output coefficients")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        ax.grid(True, alpha=0.3); ax.legend(ncol=2, frameon=True, loc="lower right")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        fig.tight_layout(); save_figure_both(fig, cfg.figure_dir, f"player{player}_rho_evolution_tracking_error_qnn"); plt.close(fig)  # EN: Adjust or save the generated figure. | 中文：调整或保存生成的图像。


def plot_W_norm_evolution(results, cfg: GameConfig) -> None:  # EN: Define the function plot_W_norm_evolution. | 中文：定义函数 plot_W_norm_evolution。
    for player in [1, 2]:  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        W_norm = results[f"W{player}_norm_hist"]  # EN: Assign or compute W_norm. | 中文：赋值或计算 W_norm。
        fig, ax = plt.subplots(figsize=(8.8, 5.2))  # EN: Assign or compute fig, ax. | 中文：赋值或计算 fig, ax。
        for m in range(cfg.M):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
            # EN: Use w_m^{(i)} notation to avoid interpreting w_{i,m} as a matrix element. | 中文：使用 w_m^{(i)} 记号，避免读者把 w_{i,m} 误解为矩阵元素。
            ax.plot(
                W_norm[:, m],
                marker="o",
                markevery=max(1, W_norm.shape[0] // 10),
                label=rf"$\|w_{{{m+1}}}^{{({player})}}\|$"
            )  # EN: Plot the norm of the m-th QNN weight vector of Player i. | 中文：绘制第 i 个玩家第 m 个 QNN 权重向量的范数。
        ax.set_xlabel(r"Policy iteration $j$")  # EN: Set the x-axis label. | 中文：设置横轴标签。
        ax.set_ylabel(rf"Weight-vector norm $\|w_m^{{({player})}}\|$")  # EN: Set the y-axis label using w_m^{(i)} notation. | 中文：使用 w_m^{(i)} 记号设置纵轴标签。
        ax.set_title(rf"Evolution of Player {player} QNN weight-vector norms")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        ax.grid(True, alpha=0.3); ax.legend(ncol=2, frameon=True)  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
        fig.tight_layout(); save_figure_both(fig, cfg.figure_dir, f"player{player}_W_norm_evolution_tracking_error_qnn"); plt.close(fig)  # EN: Adjust or save the generated figure. | 中文：调整或保存生成的图像。


def plot_closed_loop(results, cfg: GameConfig) -> None:  # EN: Define the function plot_closed_loop. | 中文：定义函数 plot_closed_loop。
    A, B1, B2 = results["A"], results["B1"], results["B2"]  # EN: Assign or compute A, B1, B2. | 中文：赋值或计算 A, B1, B2。
    K1, K2 = results["K1_final"], results["K2_final"]  # EN: Assign or compute K1, K2. | 中文：赋值或计算 K1, K2。
    T = 40  # EN: Simulate the closed-loop trajectory for 40 time steps. | 中文：闭环轨迹仿真 40 个时间步。
    X = np.zeros((T + 1, cfg.nx)); X[0] = np.array([3.0, -2.0, 1.0, 0.5, -1.0])  # EN: Assign or compute X. | 中文：赋值或计算 X。
    for k in range(T):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        e1, e2 = tracking_error(X[k], cfg.x1_star), tracking_error(X[k], cfg.x2_star)  # EN: Assign or compute e1, e2. | 中文：赋值或计算 e1, e2。
        u1, u2 = -K1 @ e1, -K2 @ e2  # EN: Assign or compute u1, u2. | 中文：赋值或计算 u1, u2。
        X[k + 1] = A @ X[k] + B1 @ u1 + B2 @ u2  # EN: Assign or compute X[k + 1]. | 中文：赋值或计算 X[k + 1]。
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]  # EN: Assign or compute colors. | 中文：赋值或计算 colors。
    fig, ax = plt.subplots(figsize=(8.8, 5.2))  # EN: Assign or compute fig, ax. | 中文：赋值或计算 fig, ax。
    for idx in range(cfg.nx):  # EN: Loop over the specified iterable or range. | 中文：遍历指定对象或范围。
        ax.plot(np.arange(T + 1), X[:, idx], color=colors[idx], label=rf"$x_{idx+1}(k)$")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
    ax.axhline(cfg.x1_star, color="#2f5aa8", linestyle="--", linewidth=1.2, alpha=0.8, label=rf"$x_1^*={cfg.x1_star}$")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
    ax.axhline(cfg.x2_star, color="#b44441", linestyle="--", linewidth=1.2, alpha=0.8, label=rf"$x_2^*={cfg.x2_star}$")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
    ax.set_xlabel(r"Time step $k$"); ax.set_ylabel("State value")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
    ax.set_title("Closed-loop state trajectories under offline-data QNN policy")  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
    ax.grid(True, alpha=0.3); ax.legend(ncol=2, frameon=True)  # EN: Configure axes, curves, labels, grid, or legend. | 中文：配置坐标轴、曲线、标签、网格或图例。
    fig.tight_layout(); save_figure_both(fig, cfg.figure_dir, "closed_loop_states_tracking_error_qnn"); plt.close(fig)  # EN: Adjust or save the generated figure. | 中文：调整或保存生成的图像。


def make_all_plots_and_outputs(results, cfg: GameConfig) -> None:  # EN: Define the function make_all_plots_and_outputs. | 中文：定义函数 make_all_plots_and_outputs。
    set_publication_style()  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    plot_closed_loop(results, cfg)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    plot_gain_convergence(results, cfg)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    plot_rho_evolution(results, cfg)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    plot_component_comparison(results, cfg)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    plot_W_norm_evolution(results, cfg)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。


# ============================================================
# 9. Main / 主函数
# ============================================================

def main() -> None:  # EN: Define the function main. | 中文：定义函数 main。
    cfg = GameConfig()  # EN: Assign or compute cfg. | 中文：赋值或计算 cfg。
    set_publication_style()  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    results = run_offline_data_direct_qnn_experiment(cfg)  # EN: Assign or compute results. | 中文：赋值或计算 results。
    make_all_plots_and_outputs(results, cfg)  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。
    print("\nExperiment finished.")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print(f"Outputs saved to: {cfg.figure_dir}/")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print(f"Offline data saved to: {os.path.join(cfg.figure_dir, cfg.offline_data_file)}")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print(f"Target levels: x1*={cfg.x1_star}, x2*={cfg.x2_star}")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print(f"QNN input dimension nz={cfg.nz}; M={cfg.M}.")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print(f"Final direct-QNN gain error: {results['gain_error_hist'][-1]:.6e}")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print(f"Final Bellman error Player 1: {results['bellman1_hist'][-1]:.6e}")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print(f"Final Bellman error Player 2: {results['bellman2_hist'][-1]:.6e}")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print(f"Closed-loop slope spectral radius: {results['spectral_radius'][0]:.6e}")  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print("\nFinal K1:"); print(results["K1_final"])  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print("\nFinal K2:"); print(results["K2_final"])  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print("\nModel-based benchmark K1:"); print(results["K1_mb"])  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print("\nModel-based benchmark K2:"); print(results["K2_mb"])  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print("\nFinal rho Player 1:"); print(results["theta1_final_rho"])  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。
    print("\nFinal rho Player 2:"); print(results["theta2_final_rho"])  # EN: Print experiment information to the console. | 中文：向控制台输出实验信息。


if __name__ == "__main__":  # EN: Run main only when this file is executed directly. | 中文：仅在直接运行本文件时执行 main。
    main()  # EN: Execute this statement in the algorithm. | 中文：执行算法中的这一语句。