
r"""
Five-dimensional pollution-control game using offline least-squares Q-learning / LSPI.

This version is written to match the matrix model in the manuscript:

    S_{t+1} = D S_t - B_1 e_{1,t} - B_2 e_{2,t},

with the signed LQ control input

    u_{i,t} = - e_{i,t},

so that the algorithmic form is

    S_{t+1} = D S_t + B_1 u_{1,t} + B_2 u_{2,t},
    u_{i,t} = -K_i S_t,
    e_{i,t} = K_i S_t.

All control-related quantities are represented as vectors/matrices:
    B_i in R^{n x m_i},
    u_i, e_i in R^{m_i},
    K_i in R^{m_i x n},
    R_i in R^{m_i x m_i}.

In the numerical experiment, n=5 and m_1=m_2=1.
Thus the plots show scalar components, but the computations still use matrix form.
"""

from __future__ import annotations

from pathlib import Path
import zipfile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# Save all outputs relative to the directory where this Python file is located.
SCRIPT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["STIXGeneral", "Times New Roman", "DejaVu Serif"]
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.spines.top"] = True
plt.rcParams["axes.spines.right"] = True
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.linewidth"] = 0.8
plt.rcParams["legend.frameon"] = True
plt.rcParams["legend.fancybox"] = True
plt.rcParams["legend.framealpha"] = 0.92
plt.rcParams["legend.edgecolor"] = "#D0D0D0"
plt.rcParams["xtick.major.width"] = 0.8
plt.rcParams["ytick.major.width"] = 0.8

# Color palette adapted from the user's latest QF reference image.
# Main palette (left to right):
#   #079B67  #52A1E8  #8D6E92  #FF8084  #FBA066  #BD58DA  #F86596
COLOR_Q = "#52A1E8"      # bright blue
COLOR_C = "#8D6E92"      # muted purple
COLOR_P1 = "#079B67"     # green
COLOR_P2 = "#FBA066"     # soft orange
COLOR_UPDATE = "#8D6E92" # muted purple for update-norm plot

COMPONENT_COLORS = [
    "#079B67",  # K_{.,1}: green
    "#52A1E8",  # K_{.,2}: blue
    "#8D6E92",  # K_{.,3}: muted purple
    "#FF8084",  # K_{.,4}: coral pink
    "#FBA066",  # K_{.,5}: soft orange
]

ACCENT_COLORS = [
    "#BD58DA",  # violet
    "#F86596",  # pink
    "#FF8084",  # coral
    "#52A1E8",  # blue
    "#079B67",  # green
]

LINEWIDTH_MAIN = 1.10
LINEWIDTH_REF = 0.90
# Thicker lines for non-K figures only.
LINEWIDTH_NONK_MAIN = 1.55
LINEWIDTH_NONK_REF = 1.20
MARKER_SIZE = 3.4
GRID_ALPHA = 0.18

# Specific colors requested in the latest revision
COLOR_J1 = "#52A1E8"  # J_1 related cost curves
COLOR_J2 = "#FBA066"  # J_2 related cost curves

def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def apply_axis_style(ax):
    ax.grid(True, alpha=GRID_ALPHA, linewidth=0.8)

    # Use a full boxed axis for all figures: top, right, bottom, and left
    # spines are all visible. This gives every plot a complete rectangular
    # border while keeping the original line colors, labels, legends, and grids.
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)

    ax.tick_params(axis="both", which="major", labelsize=10, width=0.8)

def apply_dense_k_axis_style(ax):
    """Use a denser major/minor grid for the gain-related K plots."""
    apply_axis_style(ax)
    ax.minorticks_on()
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(True, which="major", alpha=max(GRID_ALPHA, 0.20), linewidth=0.8)
    ax.grid(True, which="minor", alpha=0.12, linewidth=0.55)
    ax.tick_params(axis="both", which="minor", width=0.55, length=2.5)


def set_xaxis_from_data_start(ax, x_values):
    """
    Make the horizontal axis start from the first plotted time/iteration value.

    The axis starts exactly at the first data point. To make the first marker
    fully visible, marker clipping is disabled for line objects on the axis.
    This keeps the axis start at the real initial point without adding an
    artificial blank interval on the left.
    """
    x_values = np.asarray(x_values, dtype=float).reshape(-1)
    if x_values.size == 0:
        return

    x0 = float(x_values[0])
    x1 = float(x_values[-1])
    ax.set_xlim(x0, x1)
    ax.margins(x=0)

    # Keep the first marker visible when it lies exactly on the left axis.
    for line in ax.lines:
        marker = line.get_marker()
        if marker not in [None, "", "None", "none"]:
            line.set_clip_on(False)
            line.set_zorder(max(line.get_zorder(), 3))


def set_k_yaxis_from_zero(ax):
    """Force only K-gain plots to start from zero on the vertical axis."""
    ymin, ymax = ax.get_ylim()
    if ymax <= 0:
        ymax = 1.0
    ax.set_ylim(0.0, ymax)

def apply_legend_style(ax, **kwargs):
    """
    Apply legend style only when the axis has valid labeled artists.

    This avoids the warning:
        No artists with labels found to put in legend.
    """
    handles, labels = ax.get_legend_handles_labels()
    valid = [
        (h, lab)
        for h, lab in zip(handles, labels)
        if lab and not lab.startswith("_")
    ]

    if not valid:
        return None

    handles, labels = zip(*valid)
    leg = ax.legend(
        handles,
        labels,
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        fontsize=9,
        **kwargs,
    )
    if leg is not None:
        leg.get_frame().set_linewidth(0.6)
        leg.get_frame().set_edgecolor("#D0D0D0")
    return leg

def save_figure(fig: plt.Figure, outdir: Path, name: str) -> None:
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)

def spectral_radius(A: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(A))))

# ---------------------------------------------------------------------
# Quadratic Q-function basis
# ---------------------------------------------------------------------

def quad_basis_batch(Z: np.ndarray) -> np.ndarray:
    """
    Batch quadratic basis for z^T H z.

    For z in R^d, this returns all upper-triangular terms:
        z_i^2 and 2 z_i z_j, i<j.
    """
    Z = np.asarray(Z, dtype=float)
    _, d = Z.shape
    cols = []
    for i in range(d):
        for j in range(i, d):
            if i == j:
                cols.append(Z[:, i] * Z[:, j])
            else:
                cols.append(2.0 * Z[:, i] * Z[:, j])
    return np.column_stack(cols)

def h_to_H(h: np.ndarray, dim: int) -> np.ndarray:
    H = np.zeros((dim, dim), dtype=float)
    k = 0
    for i in range(dim):
        for j in range(i, dim):
            H[i, j] = h[k]
            H[j, i] = h[k]
            k += 1
    return 0.5 * (H + H.T)

# ---------------------------------------------------------------------
# Matrix-form pollution-control model
# ---------------------------------------------------------------------

def build_experiment_matrices():
    """
    Build the deterministic five-dimensional pollution-control model.

    D is dense, nonnegative, and row-stochastic:
        D >= 0, D 1 = 1, rho(D)=1.
    """
    D = np.array(
        [
            [0.34, 0.23, 0.16, 0.15, 0.12],
            [0.18, 0.35, 0.20, 0.15, 0.12],
            [0.13, 0.18, 0.38, 0.18, 0.13],
            [0.12, 0.15, 0.21, 0.36, 0.16],
            [0.11, 0.13, 0.17, 0.24, 0.35],
        ],
        dtype=float,
    )
    D = D / D.sum(axis=1, keepdims=True)

    # B_i are matrices in R^{n x m_i}; here m_1=m_2=1.
    B1 = np.array([[0.145], [0.115], [0.085], [0.060], [0.045]], dtype=float)
    B2 = np.array([[0.045], [0.065], [0.090], [0.120], [0.150]], dtype=float)

    # Q_i are matrices in R^{n x n}.
    Q1 = np.diag([1.25, 1.05, 0.90, 0.75, 0.60])
    Q2 = np.diag([0.60, 0.78, 0.95, 1.10, 1.30])

    # R_i are matrices in R^{m_i x m_i}; here they are 1 x 1 matrices.
    R1 = np.array([[2.60]], dtype=float)
    R2 = np.array([[2.85]], dtype=float)

    return D, B1, B2, Q1, Q2, R1, R2

def stage_cost(S: np.ndarray, u_i: np.ndarray, Q_i: np.ndarray, R_i: np.ndarray) -> float:
    """
    S^T Q_i S + u_i^T R_i u_i.
    """
    S = np.asarray(S, dtype=float).reshape(-1)
    u_i = np.asarray(u_i, dtype=float).reshape(-1, 1)
    return float(S @ Q_i @ S + (u_i.T @ R_i @ u_i).item())

def stage_cost_batch(S: np.ndarray, U_i: np.ndarray, Q_i: np.ndarray, R_i: np.ndarray) -> np.ndarray:
    """
    Batch version of S^T Q_i S + u_i^T R_i u_i.

    S shape:   (N, n)
    U_i shape: (N, m_i)
    """
    state_terms = np.einsum("bi,ij,bj->b", S, Q_i, S)
    control_terms = np.einsum("bi,ij,bj->b", U_i, R_i, U_i)
    return state_terms + control_terms

def next_state(D: np.ndarray, B1: np.ndarray, B2: np.ndarray,
               S: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """
    S_{t+1} = D S_t + B_1 u_{1,t} + B_2 u_{2,t}.
    """
    S = np.asarray(S, dtype=float).reshape(-1)
    u1 = np.asarray(u1, dtype=float).reshape(-1, 1)
    u2 = np.asarray(u2, dtype=float).reshape(-1, 1)
    return D @ S + (B1 @ u1).reshape(-1) + (B2 @ u2).reshape(-1)

def make_augmented_state(S: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """
    z = [S^T, u_1^T, u_2^T]^T.
    """
    return np.concatenate([
        np.asarray(S, dtype=float).reshape(-1),
        np.asarray(u1, dtype=float).reshape(-1),
        np.asarray(u2, dtype=float).reshape(-1),
    ])

# ---------------------------------------------------------------------
# Offline transition data
# ---------------------------------------------------------------------

def collect_offline_data(
    D: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    K1_behavior: np.ndarray,
    K2_behavior: np.ndarray,
    num_samples: int = 16000,
    state_bound: float = 2.30,
    exploration_std: float = 0.65,
    seed: int = 100,
):
    """
    Collect deterministic one-step transition data.

    The learner uses only:
        (S_k, u_{1,k}, u_{2,k}, S_{k+1}).
    D, B_1, and B_2 are used only by the simulator.
    """
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    m1 = B1.shape[1]
    m2 = B2.shape[1]

    S = rng.uniform(-state_bound, state_bound, size=(num_samples, n))

    Eps1 = rng.normal(0.0, exploration_std, size=(num_samples, m1))
    Eps2 = rng.normal(0.0, exploration_std, size=(num_samples, m2))

    U1 = -(S @ K1_behavior.T) + Eps1
    U2 = -(S @ K2_behavior.T) + Eps2

    U1 = np.clip(U1, -1.40, 1.40)
    U2 = np.clip(U2, -1.40, 1.40)

    S_next = S @ D.T + U1 @ B1.T + U2 @ B2.T

    return {"S": S, "u1": U1, "u2": U2, "S_next": S_next}

# ---------------------------------------------------------------------
# LSPI / Q-learning policy evaluation and improvement
# ---------------------------------------------------------------------

def policy_evaluation_lstdq(
    data: dict[str, np.ndarray],
    K1: np.ndarray,
    K2: np.ndarray,
    Q_i: np.ndarray,
    R_i: np.ndarray,
    player: int,
    gamma: float,
    ridge: float = 1e-6,
) -> np.ndarray:
    """
    Least-squares Bellman policy evaluation for Player i.
    """
    S = data["S"]
    U1 = data["u1"]
    U2 = data["u2"]
    S_next = data["S_next"]

    n = S.shape[1]
    m1 = U1.shape[1]
    m2 = U2.shape[1]
    z_dim = n + m1 + m2
    phi_dim = z_dim * (z_dim + 1) // 2

    U1_next = -(S_next @ K1.T)
    U2_next = -(S_next @ K2.T)

    Z_now = np.hstack([S, U1, U2])
    Z_next = np.hstack([S_next, U1_next, U2_next])

    A = quad_basis_batch(Z_now) - gamma * quad_basis_batch(Z_next)

    if player == 1:
        b = stage_cost_batch(S, U1, Q_i, R_i)
    elif player == 2:
        b = stage_cost_batch(S, U2, Q_i, R_i)
    else:
        raise ValueError("player must be 1 or 2")

    lhs = A.T @ A + ridge * np.eye(phi_dim)
    rhs = A.T @ b
    h = np.linalg.solve(lhs, rhs)
    return h_to_H(h, z_dim)

def improve_policies_from_H(
    H1: np.ndarray,
    H2: np.ndarray,
    K1_old: np.ndarray,
    K2_old: np.ndarray,
    n: int,
    m1: int,
    m2: int,
    smoothing: float = 0.10,
    control_ridge: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Matrix-form policy improvement.

    For Player 1:
        K_1^+ = H_{u_1u_1}^{-1} (H_{u_1x} - H_{u_1u_2} K_2).

    For Player 2:
        K_2^+ = H_{u_2u_2}^{-1} (H_{u_2x} - H_{u_2u_1} K_1).

    The update is simultaneous: K_1^+ uses K_2_old, and K_2^+ uses K_1_old.
    """
    x = slice(0, n)
    u1 = slice(n, n + m1)
    u2 = slice(n + m1, n + m1 + m2)

    H1_u1u1 = H1[u1, u1]
    H1_u1x = H1[u1, x]
    H1_u1u2 = H1[u1, u2]

    H2_u2u2 = H2[u2, u2]
    H2_u2x = H2[u2, x]
    H2_u2u1 = H2[u2, u1]

    H1_u1u1_reg = H1_u1u1 + control_ridge * np.eye(m1)
    H2_u2u2_reg = H2_u2u2 + control_ridge * np.eye(m2)

    K1_raw = np.linalg.solve(H1_u1u1_reg, H1_u1x - H1_u1u2 @ K2_old)
    K2_raw = np.linalg.solve(H2_u2u2_reg, H2_u2x - H2_u2u1 @ K1_old)

    K1_new = (1.0 - smoothing) * K1_old + smoothing * K1_raw
    K2_new = (1.0 - smoothing) * K2_old + smoothing * K2_raw
    return K1_new, K2_new

def lspi_two_player(
    data: dict[str, np.ndarray],
    Q1: np.ndarray,
    Q2: np.ndarray,
    R1: np.ndarray,
    R2: np.ndarray,
    gamma: float = 0.94,
    max_iter: int = 45,
    tol: float = 1e-8,
    ridge: float = 1e-6,
):
    n = data["S"].shape[1]
    m1 = data["u1"].shape[1]
    m2 = data["u2"].shape[1]

    K1 = np.zeros((m1, n), dtype=float)
    K2 = np.zeros((m2, n), dtype=float)

    K1_hist = [K1.copy()]
    K2_hist = [K2.copy()]
    update_norms = []

    for _ in range(max_iter):
        H1 = policy_evaluation_lstdq(data, K1, K2, Q1, R1, 1, gamma, ridge)
        H2 = policy_evaluation_lstdq(data, K1, K2, Q2, R2, 2, gamma, ridge)

        K1_new, K2_new = improve_policies_from_H(
            H1, H2, K1, K2, n=n, m1=m1, m2=m2, smoothing=0.10
        )

        delta = float(np.linalg.norm(K1_new - K1) + np.linalg.norm(K2_new - K2))
        update_norms.append(delta)

        K1, K2 = K1_new, K2_new
        K1_hist.append(K1.copy())
        K2_hist.append(K2.copy())

        if delta < tol:
            break

    # For m_i=1, store histories as (iteration, n) for plotting.
    return {
        "K1": K1,
        "K2": K2,
        "K1_hist": np.asarray(K1_hist).reshape(len(K1_hist), n),
        "K2_hist": np.asarray(K2_hist).reshape(len(K2_hist), n),
        "update_norms": np.asarray(update_norms),
    }

# ---------------------------------------------------------------------
# Model-based reference policy iteration
# ---------------------------------------------------------------------

def solve_value_matrix(
    D: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    Q_i: np.ndarray,
    R_i: np.ndarray,
    gamma: float,
    player: int,
) -> np.ndarray:
    n = D.shape[0]
    F = D - B1 @ K1 - B2 @ K2

    if player == 1:
        M = Q_i + K1.T @ R_i @ K1
    elif player == 2:
        M = Q_i + K2.T @ R_i @ K2
    else:
        raise ValueError("player must be 1 or 2")

    A = np.eye(n * n) - gamma * np.kron(F.T, F.T)
    vecP = np.linalg.solve(A, M.reshape(-1, order="F"))
    P = vecP.reshape(n, n, order="F")
    return 0.5 * (P + P.T)

def build_model_based_H(
    D: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    P: np.ndarray,
    Q_i: np.ndarray,
    R_i: np.ndarray,
    player: int,
    gamma: float,
) -> np.ndarray:
    n = D.shape[0]
    m1 = B1.shape[1]
    m2 = B2.shape[1]
    z_dim = n + m1 + m2

    H = np.zeros((z_dim, z_dim), dtype=float)
    x = slice(0, n)
    u1 = slice(n, n + m1)
    u2 = slice(n + m1, n + m1 + m2)

    H[x, x] = Q_i + gamma * D.T @ P @ D

    H[x, u1] = gamma * D.T @ P @ B1
    H[u1, x] = H[x, u1].T

    H[x, u2] = gamma * D.T @ P @ B2
    H[u2, x] = H[x, u2].T

    H[u1, u1] = gamma * B1.T @ P @ B1
    H[u2, u2] = gamma * B2.T @ P @ B2
    H[u1, u2] = gamma * B1.T @ P @ B2
    H[u2, u1] = H[u1, u2].T

    if player == 1:
        H[u1, u1] += R_i
    elif player == 2:
        H[u2, u2] += R_i
    else:
        raise ValueError("player must be 1 or 2")

    return 0.5 * (H + H.T)

def model_based_reference(
    D: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    Q1: np.ndarray,
    Q2: np.ndarray,
    R1: np.ndarray,
    R2: np.ndarray,
    gamma: float,
    max_iter: int = 300,
    tol: float = 1e-13,
):
    n = D.shape[0]
    m1 = B1.shape[1]
    m2 = B2.shape[1]

    K1 = np.zeros((m1, n), dtype=float)
    K2 = np.zeros((m2, n), dtype=float)

    K1_hist = [K1.copy()]
    K2_hist = [K2.copy()]

    for _ in range(max_iter):
        P1 = solve_value_matrix(D, B1, B2, K1, K2, Q1, R1, gamma, 1)
        P2 = solve_value_matrix(D, B1, B2, K1, K2, Q2, R2, gamma, 2)

        H1 = build_model_based_H(D, B1, B2, P1, Q1, R1, 1, gamma)
        H2 = build_model_based_H(D, B1, B2, P2, Q2, R2, 2, gamma)

        K1_new, K2_new = improve_policies_from_H(
            H1, H2, K1, K2, n=n, m1=m1, m2=m2, smoothing=0.60
        )

        delta = float(np.linalg.norm(K1_new - K1) + np.linalg.norm(K2_new - K2))
        K1, K2 = K1_new, K2_new
        K1_hist.append(K1.copy())
        K2_hist.append(K2.copy())

        if delta < tol:
            break

    return {
        "K1": K1,
        "K2": K2,
        "K1_hist": np.asarray(K1_hist).reshape(len(K1_hist), n),
        "K2_hist": np.asarray(K2_hist).reshape(len(K2_hist), n),
    }

# ---------------------------------------------------------------------
# Closed-loop simulation and evaluation
# ---------------------------------------------------------------------

def simulate_closed_loop(
    D: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    S0: np.ndarray,
    horizon: int,
):
    n = D.shape[0]
    m1 = B1.shape[1]
    m2 = B2.shape[1]

    S = np.zeros((horizon + 1, n), dtype=float)
    U1 = np.zeros((horizon, m1), dtype=float)
    U2 = np.zeros((horizon, m2), dtype=float)
    E1 = np.zeros((horizon, m1), dtype=float)
    E2 = np.zeros((horizon, m2), dtype=float)

    S[0] = np.asarray(S0, dtype=float).reshape(-1)

    for t in range(horizon):
        U1[t] = -(K1 @ S[t]).reshape(-1)
        U2[t] = -(K2 @ S[t]).reshape(-1)
        E1[t] = -U1[t]
        E2[t] = -U2[t]
        S[t + 1] = next_state(D, B1, B2, S[t], U1[t], U2[t])

    return {"S": S, "u1": U1, "u2": U2, "e1": E1, "e2": E2}

def cumulative_discounted_cost(sim, Q1, Q2, R1, R2, gamma):
    S = sim["S"]
    U1 = sim["u1"]
    U2 = sim["u2"]
    T = U1.shape[0]

    J1 = np.zeros(T)
    J2 = np.zeros(T)

    for t in range(T):
        ell1 = stage_cost(S[t], U1[t], Q1, R1)
        ell2 = stage_cost(S[t], U2[t], Q2, R2)
        J1[t] = (J1[t - 1] if t > 0 else 0.0) + (gamma ** t) * ell1
        J2[t] = (J2[t - 1] if t > 0 else 0.0) + (gamma ** t) * ell2

    return J1, J2

def discounted_cost(sim, Q1, Q2, R1, R2, gamma):
    J1, J2 = cumulative_discounted_cost(sim, Q1, Q2, R1, R2, gamma)
    return float(J1[-1]), float(J2[-1])

def evaluate_cost_by_iteration(D, B1, B2, K1_hist, K2_hist, Q1, Q2, R1, R2, gamma, S0, horizon=70):
    J1_list, J2_list = [], []
    for k in range(K1_hist.shape[0]):
        K1 = K1_hist[k:k + 1, :]
        K2 = K2_hist[k:k + 1, :]
        sim = simulate_closed_loop(D, B1, B2, K1, K2, S0, horizon)
        J1, J2 = discounted_cost(sim, Q1, Q2, R1, R2, gamma)
        J1_list.append(J1)
        J2_list.append(J2)
    return np.asarray(J1_list), np.asarray(J2_list)

# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------

def plot_gain_convergence(K1_hist, K2_hist, K1_c, K2_c, outdir):
    n = K1_c.size
    it = np.arange(K1_hist.shape[0])
    fig, axes = plt.subplots(2, n, figsize=(15.0, 5.8), sharex=True)

    for j in range(n):
        y1_ref = np.full_like(it, K1_c.ravel()[j], dtype=float)
        y2_ref = np.full_like(it, K2_c.ravel()[j], dtype=float)

        axes[0, j].plot(
            it, K1_hist[:, j],
            color=COLOR_Q, linestyle='-', marker='o',
            markersize=MARKER_SIZE, linewidth=LINEWIDTH_MAIN,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor='auto',
            label=r'$K_1^Q$'
        )
        axes[0, j].plot(
            it, y1_ref,
            color=COLOR_C, linestyle='--',
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor='auto',
            label=r'$K_1^C$'
        )
        axes[0, j].set_title(rf'$K_{{1,{j+1}}}$', fontsize=12)
        set_xaxis_from_data_start(axes[0, j], it)
        set_k_yaxis_from_zero(axes[0, j])
        apply_dense_k_axis_style(axes[0, j])

        axes[1, j].plot(
            it, K2_hist[:, j],
            color=COLOR_Q, linestyle='-', marker='o',
            markersize=MARKER_SIZE, linewidth=LINEWIDTH_MAIN,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor='auto',
            label=r'$K_2^Q$'
        )
        axes[1, j].plot(
            it, y2_ref,
            color=COLOR_C, linestyle='--',
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor='auto',
            label=r'$K_2^C$'
        )
        axes[1, j].set_title(rf'$K_{{2,{j+1}}}$', fontsize=12)
        axes[1, j].set_xlabel('Iteration', fontsize=11)
        set_xaxis_from_data_start(axes[1, j], it)
        set_k_yaxis_from_zero(axes[1, j])
        apply_dense_k_axis_style(axes[1, j])

    axes[0, 0].set_ylabel('Player 1', fontsize=11)
    axes[1, 0].set_ylabel('Player 2', fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle('Feedback gain convergence', fontsize=14, y=0.995)
    fig.legend(
        handles, labels,
        loc='upper center', bbox_to_anchor=(0.5, 0.955),
        ncol=2, frameon=False, fontsize=10
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save_figure(fig, outdir, 'K_i_convergence')

def plot_gain_comparison(K1_q, K2_q, K1_c, K2_c, outdir):
    """
    Clearer gain comparison:
    - top row: K^Q and K^C shown as paired point/line (dumbbell-style)
    - bottom row: component-wise difference ΔK = K^Q - K^C
    """
    def _panel(ax_top, ax_bot, K_q, K_c, player_idx, main_color, ref_color):
        kq = K_q.ravel()
        kc = K_c.ravel()
        x = np.arange(1, len(kq) + 1)
        delta = kq - kc

        for xi, yq, yc in zip(x, kq, kc):
            ax_top.vlines(xi, min(yq, yc), max(yq, yc), color="#CFCFCF", linewidth=1.4, zorder=1)

        ax_top.plot(
            x, kq,
            color=main_color, linestyle="-", linewidth=LINEWIDTH_MAIN,
            markerfacecolor="auto",
            label=rf"$K_{player_idx}^Q$"
        )
        ax_top.plot(
            x, kc,
            color=ref_color, linestyle="--", linewidth=LINEWIDTH_REF,
            label=rf"$K_{player_idx}^C$"
        )

        ymin = min(kq.min(), kc.min())
        ymax = max(kq.max(), kc.max())
        yr = max(ymax - ymin, 1e-4)
        ax_top.set_ylim(ymin - 0.25 * yr, ymax + 0.35 * yr)

        for xi, d in zip(x, delta):
            ax_top.text(
                xi, max(kq[xi - 1], kc[xi - 1]) + 0.06 * yr,
                f"Δ={d:+.2e}",
                ha="center", va="bottom", fontsize=7.5, color="#555555",
            )

        ax_top.set_title(f"Player {player_idx}", fontsize=13)
        ax_top.set_ylabel("Gain value", fontsize=11)
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([rf"$K_{{{player_idx},{j}}}$" for j in x], fontsize=10)
        apply_axis_style(ax_top)
        apply_legend_style(ax_top, loc="best")

        ax_bot.bar(
            x, delta,
            width=0.58, color=main_color, alpha=0.85,
            edgecolor="white", linewidth=0.8,
        )
        ax_bot.axhline(0.0, color="#4B5563", linestyle=":", linewidth=1.0)
        ax_bot.set_xlabel("Gain component", fontsize=11)
        ax_bot.set_ylabel(r"$K^Q-K^C$", fontsize=10)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([rf"$K_{{{player_idx},{j}}}$" for j in x], fontsize=10)
        apply_axis_style(ax_bot)

    fig = plt.figure(figsize=(12.2, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.1], hspace=0.30, wspace=0.24)

    _panel(
        fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]),
        K1_q, K1_c, 1, COLOR_P1, ACCENT_COLORS[0]
    )
    _panel(
        fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]),
        K2_q, K2_c, 2, COLOR_P2, ACCENT_COLORS[1]
    )

    fig.tight_layout()
    save_figure(fig, outdir, "K_i_comparison")

def plot_gain_overlay(K1_hist, K2_hist, K1_c, K2_c, outdir):
    """
    Plot the gain trajectories with model-based reference values.

    Solid colored curves show the Q-learning gain trajectories K^Q.
    Dashed curves show the model-based reference gains K^C.
    The same color is used for the same gain component.
    """
    def _panel(ax, K_hist, K_c, player_idx):
        it = np.arange(K_hist.shape[0])
        for j in range(K_hist.shape[1]):
            y = K_hist[:, j]
            y_ref = np.full_like(it, K_c.ravel()[j], dtype=float)
            color = COMPONENT_COLORS[j % len(COMPONENT_COLORS)]

            ax.fill_between(it, 0.0, y, color=color, alpha=0.12, linewidth=0.0)
            ax.plot(
                it, y,
                color=color,
                linewidth=LINEWIDTH_MAIN,
                marker='o',
                markersize=3.0,
                markevery=(0, max(1, len(it) // 10)),
                markerfacecolor='auto',
                markeredgewidth=0.45,
                label=rf'$K_{{{player_idx},{j+1}}}^Q$'
            )
            ax.plot(
                it, y_ref,
                color=color,
                linestyle='--',
                linewidth=LINEWIDTH_REF,
                markersize=2.8,
                markevery=(0, max(1, len(it) // 10)),
                markerfacecolor='auto',
                markeredgewidth=0.45,
                alpha=0.95,
                label=rf'$K_{{{player_idx},{j+1}}}^C$'
            )

        ax.axhline(0.0, color='#4B5563', linestyle=':', linewidth=0.9)
        ax.set_title(f'Player {player_idx}', fontsize=13)
        ax.set_xlabel('Q-learning iteration', fontsize=11)
        ax.set_ylabel('Gain value', fontsize=11)
        set_xaxis_from_data_start(ax, it)
        set_k_yaxis_from_zero(ax)
        apply_dense_k_axis_style(ax)
        apply_legend_style(ax, ncol=2, loc='lower right')

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    _panel(axes[0], K1_hist, K1_c, 1)
    _panel(axes[1], K2_hist, K2_c, 2)
    fig.tight_layout()
    save_figure(fig, outdir, 'K_i_overlay')

def plot_state_trajectories(sim_q, sim_c, S_star, outdir, save_actual_level: bool = False):
    S_q = sim_q['S']
    t = np.arange(S_q.shape[0])
    n = S_q.shape[1]

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for j in range(n):
        ax.plot(
            t, S_q[:, j],
            color=COMPONENT_COLORS[j],
            linestyle='-',
            linewidth=LINEWIDTH_NONK_MAIN,
            marker='o',
            markersize=2.8,
            markevery=(0, max(1, len(t) // 10)),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            label=rf'$S_{{{j+1}}}^Q$'
        )
    ax.axhline(0.0, linestyle=':', linewidth=LINEWIDTH_NONK_REF, color='#4B5563')
    ax.set_title('Pollution-state deviation', fontsize=13)
    ax.set_xlabel('Time step', fontsize=11)
    ax.set_ylabel('Pollution-state deviation', fontsize=11)
    set_xaxis_from_data_start(ax, t)
    apply_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc='upper right')
    fig.tight_layout()
    save_figure(fig, outdir, 'S_t')

    # The actual-level plot contains the same closed-loop state information
    # as S_t, only shifted by S_star.  To avoid saving repeated figures, it is
    # disabled by default.  Set save_actual_level=True if this additional
    # representation is needed for an appendix.
    if not save_actual_level:
        return

    Sa_q = S_star.reshape(1, -1) + S_q
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for j in range(n):
        ax.plot(
            t, Sa_q[:, j],
            color=COMPONENT_COLORS[j],
            linestyle='-',
            linewidth=LINEWIDTH_NONK_MAIN,
            marker='o',
            markersize=2.8,
            markevery=(0, max(1, len(t) // 10)),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            label=rf'$(S_{{{j+1}}}^a)^Q$'
        )
        ref_line = np.full_like(t, S_star[j], dtype=float)
        ax.plot(
            t, ref_line,
            linestyle=':',
            linewidth=LINEWIDTH_NONK_REF,
            color=COMPONENT_COLORS[j],
            alpha=0.80,
        )
    ax.set_title('Actual pollution level', fontsize=13)
    ax.set_xlabel('Time step', fontsize=11)
    ax.set_ylabel('Actual pollution level', fontsize=11)
    set_xaxis_from_data_start(ax, t)
    apply_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc='upper right')
    fig.tight_layout()
    save_figure(fig, outdir, 'actual_pollution_level')

def plot_abatement(sim_q, sim_c, outdir):
    """
    Clearer abatement plot:
    - left column: absolute trajectories for each player
    - right column: small difference panel Δe_i = e_i^Q - e_i^C
    """
    t = np.arange(sim_q["e1"].shape[0])
    e1_q = sim_q["e1"][:, 0]
    e2_q = sim_q["e2"][:, 0]
    e1_c = sim_c["e1"][:, 0]
    e2_c = sim_c["e2"][:, 0]

    fig = plt.figure(figsize=(11.4, 6.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1.0], hspace=0.34, wspace=0.28)

    def _row(ax_main, ax_diff, eq, ec, color_q, color_c, idx):
        ax_main.plot(
            t, eq, color=color_q, linestyle="-", linewidth=LINEWIDTH_NONK_MAIN,
            marker="o", markersize=3.2, markevery=(0, 6),
            markerfacecolor="auto", markeredgewidth=0.45,
            label=rf"$e_{idx}^Q$"
        )
        ax_main.plot(
            t, ec, color=color_c, linestyle="--", linewidth=LINEWIDTH_NONK_REF,
            label=rf"$e_{idx}^C$"
        )
        ax_main.axhline(0.0, linestyle=":", linewidth=LINEWIDTH_NONK_REF, color="#4B5563")
        ax_main.set_ylabel(rf"$e_{idx}$", fontsize=11)
        ax_main.set_title(f"Player {idx}", fontsize=12)
        apply_axis_style(ax_main)
        apply_legend_style(ax_main, loc="best")

        delta = eq - ec
        ax_diff.plot(
            t, delta, color=color_q, linewidth=LINEWIDTH_NONK_MAIN,
            marker="o", markersize=2.8, markevery=(0, 6),
            markerfacecolor="auto", markeredgewidth=0.45,
        )
        ax_diff.fill_between(t, 0.0, delta, color=color_q, alpha=0.18)
        ax_diff.axhline(0.0, linestyle=":", linewidth=LINEWIDTH_NONK_REF, color="#4B5563")
        span = max(np.max(np.abs(delta)), 1e-8)
        ax_diff.set_ylim(-1.25 * span, 1.25 * span)
        ax_diff.set_ylabel(rf"$\Delta e_{idx}$", fontsize=10)
        ax_diff.set_title(rf"Difference: $\Delta e_{idx}=e_{idx}^Q-e_{idx}^C$", fontsize=11)
        apply_axis_style(ax_diff)

    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[0, 1])
    ax10 = fig.add_subplot(gs[1, 0])
    ax11 = fig.add_subplot(gs[1, 1])

    _row(ax00, ax01, e1_q, e1_c, COLOR_P1, ACCENT_COLORS[0], 1)
    _row(ax10, ax11, e2_q, e2_c, COLOR_P2, ACCENT_COLORS[1], 2)

    ax10.set_xlabel("Time step", fontsize=11)
    ax11.set_xlabel("Time step", fontsize=11)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.10, hspace=0.34, wspace=0.28)
    save_figure(fig, outdir, "e_t")

def plot_cumulative_cost(sim_q, sim_c, Q1, Q2, R1, R2, gamma, outdir):
    """
    Plot the cumulative discounted costs of the two players in one axis.

    The two curves are placed in the same figure to save space and to make the
    comparison between Player 1 and Player 2 clearer. The rest of the plotting
    style is unchanged.
    """
    J1_q, J2_q = cumulative_discounted_cost(sim_q, Q1, Q2, R1, R2, gamma)
    J1_c, J2_c = cumulative_discounted_cost(sim_c, Q1, Q2, R1, R2, gamma)
    t = np.arange(len(J1_q))

    fig, ax = plt.subplots(figsize=(8.2, 4.6))

    ax.plot(
        t, J1_q,
        color=COLOR_J1, linestyle="-", linewidth=LINEWIDTH_NONK_MAIN,
        marker="o", markersize=MARKER_SIZE, markevery=(0, 4),
        markerfacecolor="auto", markeredgewidth=0.45,
        label=r"$J_1^Q(t)$"
    )
    ax.plot(
        t, J2_q,
        color=COLOR_J2, linestyle="-", linewidth=LINEWIDTH_NONK_MAIN,
        marker="s", markersize=MARKER_SIZE, markevery=(0, 4),
        markerfacecolor="auto", markeredgewidth=0.45,
        label=r"$J_2^Q(t)$"
    )

    ax.set_title("Cumulative discounted cost", fontsize=13)
    ax.set_xlabel("Time step", fontsize=11)
    ax.set_ylabel("Cumulative discounted cost", fontsize=11)
    set_xaxis_from_data_start(ax, t)
    apply_axis_style(ax)
    apply_legend_style(ax, loc="lower right")

    fig.tight_layout()
    save_figure(fig, outdir, "J_t_cumulative")

    return J1_q[-1], J2_q[-1], J1_c[-1], J2_c[-1]

def plot_update_norm(update_norms, outdir):
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    it = np.arange(1, len(update_norms) + 1)
    ax.semilogy(
        it,
        update_norms,
        color=COLOR_UPDATE, marker="o",
        markersize=MARKER_SIZE, linewidth=LINEWIDTH_NONK_MAIN,
        markerfacecolor="auto", markeredgewidth=0.45
    )
    ax.set_title("Gain update norm", fontsize=13)
    ax.set_xlabel("Q-learning iteration", fontsize=11)
    ax.set_ylabel(r"$\|K^{j+1}-K^j\|$", fontsize=11)
    set_xaxis_from_data_start(ax, it)
    apply_axis_style(ax)
    fig.tight_layout()
    save_figure(fig, outdir, "gain_update_norm")

def plot_iteration_cost(J1_hist, J2_hist, outdir):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    it = np.arange(len(J1_hist))
    ax.plot(
        it, J1_hist,
        color=COLOR_J1, marker="o", markersize=MARKER_SIZE,
        linewidth=LINEWIDTH_NONK_MAIN, markerfacecolor="auto",
        markeredgewidth=0.45, label=r"$\mathcal{J}_1$"
    )
    ax.plot(
        it, J2_hist,
        color=COLOR_J2, marker="s", markersize=MARKER_SIZE,
        linewidth=LINEWIDTH_NONK_MAIN, markerfacecolor="auto",
        markeredgewidth=0.45, label=r"$\mathcal{J}_2$"
    )
    ax.set_title("Discounted cost by iteration", fontsize=13)
    ax.set_xlabel("Q-learning iteration", fontsize=11)
    ax.set_ylabel(r"Total discounted cost $\mathcal{J}_i$", fontsize=11)
    set_xaxis_from_data_start(ax, it)
    apply_axis_style(ax)
    apply_legend_style(ax)
    fig.tight_layout()
    save_figure(fig, outdir, "calJ_vs_iteration")

def plot_all_figures_summary(
    sim_q, sim_c, S_star,
    Q1, Q2, R1, R2, gamma,
    K1_hist, K2_hist, K1_q, K2_q, K1_c, K2_c,
    update_norms, J1_hist, J2_hist, outdir
):
    """
    Create the summary figure without the abatement-adjustment plot and
    without the final bar chart of learned/reference gains.

    The removed plots were:
        1) Abatement adjustments
        2) Learned and reference feedback gains
    """
    J1_q_t, J2_q_t = cumulative_discounted_cost(sim_q, Q1, Q2, R1, R2, gamma)
    t_cost = np.arange(len(J1_q_t))
    S_q = sim_q['S']
    t_state = np.arange(S_q.shape[0])
    S_a = S_star.reshape(1, -1) + S_q

    fig = plt.figure(figsize=(14.0, 14.2))
    gs = fig.add_gridspec(4, 2, hspace=0.42, wspace=0.24)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(
        t_cost, J1_q_t,
        color=COLOR_J1,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker='o',
        markersize=2.8,
        markevery=(0, 4),
        markerfacecolor='auto',
        markeredgewidth=0.45,
        label=r'$J_1^Q(t)$',
    )
    ax.plot(
        t_cost, J2_q_t,
        color=COLOR_J2,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker='s',
        markersize=2.8,
        markevery=(0, 4),
        markerfacecolor='auto',
        markeredgewidth=0.45,
        label=r'$J_2^Q(t)$',
    )
    ax.set_title('Cumulative discounted cost', fontsize=12)
    ax.set_xlabel('Time step', fontsize=10)
    ax.set_ylabel('Cost', fontsize=10)
    set_xaxis_from_data_start(ax, t_cost)
    apply_axis_style(ax)
    apply_legend_style(ax, loc='lower right')

    ax = fig.add_subplot(gs[0, 1])
    it_cost = np.arange(len(J1_hist))
    ax.plot(
        it_cost, J1_hist,
        color=COLOR_J1,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker='o',
        markersize=2.8,
        markerfacecolor='auto',
        markeredgewidth=0.45,
        label=r'$\mathcal{J}_1$',
    )
    ax.plot(
        it_cost, J2_hist,
        color=COLOR_J2,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker='s',
        markersize=2.8,
        markerfacecolor='auto',
        markeredgewidth=0.45,
        label=r'$\mathcal{J}_2$',
    )
    ax.set_title('Discounted cost by iteration', fontsize=12)
    ax.set_xlabel('Q-learning iteration', fontsize=10)
    ax.set_ylabel('Cost', fontsize=10)
    set_xaxis_from_data_start(ax, it_cost)
    apply_axis_style(ax)
    apply_legend_style(ax, loc='best')

    ax = fig.add_subplot(gs[1, 0])
    it = np.arange(K1_hist.shape[0])
    for j in range(K1_hist.shape[1]):
        y = K1_hist[:, j]
        y_ref = np.full_like(it, K1_c.ravel()[j], dtype=float)
        c = COMPONENT_COLORS[j % len(COMPONENT_COLORS)]
        ax.plot(
            it, y,
            color=c,
            linewidth=LINEWIDTH_MAIN,
            marker='o',
            markersize=2.6,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            label=rf'$K_{{1,{j+1}}}^Q$',
        )
        ax.plot(
            it, y_ref,
            color=c,
            linestyle='--',
            linewidth=LINEWIDTH_REF,
            markersize=2.4,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            alpha=0.95,
        )
        ax.fill_between(it, y_ref, y, color=c, alpha=0.10)
    ax.set_title('Player 1 gain trajectories', fontsize=12)
    ax.set_xlabel('Q-learning iteration', fontsize=10)
    ax.set_ylabel('Gain value', fontsize=10)
    set_xaxis_from_data_start(ax, it)
    set_k_yaxis_from_zero(ax)
    apply_dense_k_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc='lower right')

    ax = fig.add_subplot(gs[1, 1])
    it = np.arange(K2_hist.shape[0])
    for j in range(K2_hist.shape[1]):
        y = K2_hist[:, j]
        y_ref = np.full_like(it, K2_c.ravel()[j], dtype=float)
        c = COMPONENT_COLORS[j % len(COMPONENT_COLORS)]
        ax.plot(
            it, y,
            color=c,
            linewidth=LINEWIDTH_MAIN,
            marker='o',
            markersize=2.6,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            label=rf'$K_{{2,{j+1}}}^Q$',
        )
        ax.plot(
            it, y_ref,
            color=c,
            linestyle='--',
            linewidth=LINEWIDTH_REF,
            markersize=2.4,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            alpha=0.95,
        )
        ax.fill_between(it, y_ref, y, color=c, alpha=0.10)
    ax.set_title('Player 2 gain trajectories', fontsize=12)
    ax.set_xlabel('Q-learning iteration', fontsize=10)
    ax.set_ylabel('Gain value', fontsize=10)
    set_xaxis_from_data_start(ax, it)
    set_k_yaxis_from_zero(ax)
    apply_dense_k_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc='lower right')

    ax = fig.add_subplot(gs[2, 0])
    for j in range(S_q.shape[1]):
        ax.plot(
            t_state, S_q[:, j],
            color=COMPONENT_COLORS[j],
            linewidth=LINEWIDTH_NONK_MAIN,
            marker='o',
            markersize=2.6,
            markevery=(0, max(1, len(t_state) // 10)),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            label=rf'$S_{{{j+1}}}^Q$',
        )
    ax.axhline(0.0, color='#4B5563', linestyle=':', linewidth=0.9)
    ax.set_title('Pollution-state deviation', fontsize=12)
    ax.set_xlabel('Time step', fontsize=10)
    ax.set_ylabel('Deviation', fontsize=10)
    set_xaxis_from_data_start(ax, t_state)
    apply_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc='best')

    ax = fig.add_subplot(gs[2, 1])
    for j in range(S_a.shape[1]):
        ax.plot(
            t_state, S_a[:, j],
            color=COMPONENT_COLORS[j],
            linewidth=LINEWIDTH_NONK_MAIN,
            marker='o',
            markersize=2.6,
            markevery=(0, max(1, len(t_state) // 10)),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            label=rf'$(S_{{{j+1}}}^a)^Q$',
        )
        ref_line = np.full_like(t_state, S_star[j], dtype=float)
        ax.plot(
            t_state, ref_line,
            color=COMPONENT_COLORS[j],
            linestyle=':',
            linewidth=0.8,
            markersize=2.2,
            markevery=max(1, len(t_state) // 12),
            markerfacecolor='auto',
            markeredgewidth=0.45,
            alpha=0.8,
        )
    ax.set_title('Actual pollution level', fontsize=12)
    ax.set_xlabel('Time step', fontsize=10)
    ax.set_ylabel('Level', fontsize=10)
    set_xaxis_from_data_start(ax, t_state)
    apply_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc='best')

    ax = fig.add_subplot(gs[3, 0])
    it_up = np.arange(1, len(update_norms) + 1)
    ax.semilogy(
        it_up,
        update_norms,
        color=COLOR_UPDATE,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker='o',
        markersize=2.8,
        markerfacecolor='auto',
        markeredgewidth=0.45,
    )
    ax.set_title('Gain update norm', fontsize=12)
    ax.set_xlabel('Q-learning iteration', fontsize=10)
    ax.set_ylabel(r'$\|K^{j+1}-K^j\|$', fontsize=10)
    set_xaxis_from_data_start(ax, it_up)
    apply_axis_style(ax)

    ax = fig.add_subplot(gs[3, 1])
    # Keep the empty summary panel boxed as well, so the summary figure
    # is consistent with the full-border style.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)

    fig.subplots_adjust(
        left=0.06,
        right=0.98,
        top=0.96,
        bottom=0.06,
        hspace=0.42,
        wspace=0.28,
    )
    save_figure(fig, outdir, 'all_figures_summary')

def plot_summary_individual_figures(
    sim_q, sim_c, S_star,
    Q1, Q2, R1, R2, gamma,
    K1_hist, K2_hist, K1_q, K2_q, K1_c, K2_c,
    update_norms, J1_hist, J2_hist, outdir
):
    """
    Save each panel used in all_figures_summary as an individual figure.

    The summary figure itself is still saved by plot_all_figures_summary.
    This function only adds separate versions of the panels in the summary:
        1) summary_cumulative_discounted_cost
        2) summary_discounted_cost_by_iteration
        3) summary_player1_gain_trajectories
        4) summary_player2_gain_trajectories
        5) summary_pollution_state_deviation
        6) summary_actual_pollution_level
        7) summary_gain_update_norm
    """
    J1_q_t, J2_q_t = cumulative_discounted_cost(sim_q, Q1, Q2, R1, R2, gamma)
    t_cost = np.arange(len(J1_q_t))
    S_q = sim_q["S"]
    t_state = np.arange(S_q.shape[0])
    S_a = S_star.reshape(1, -1) + S_q

    # 1) cumulative discounted cost
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(
        t_cost, J1_q_t,
        color=COLOR_J1,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker="o",
        markersize=2.8,
        markevery=(0, 4),
        markerfacecolor="auto",
        markeredgewidth=0.45,
        label=r"$J_1^Q(t)$",
    )
    ax.plot(
        t_cost, J2_q_t,
        color=COLOR_J2,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker="s",
        markersize=2.8,
        markevery=(0, 4),
        markerfacecolor="auto",
        markeredgewidth=0.45,
        label=r"$J_2^Q(t)$",
    )
    ax.set_title("Cumulative discounted cost", fontsize=12)
    ax.set_xlabel("Time step", fontsize=10)
    ax.set_ylabel("Cost", fontsize=10)
    set_xaxis_from_data_start(ax, t_cost)
    apply_axis_style(ax)
    apply_legend_style(ax, loc="lower right")
    fig.tight_layout()
    save_figure(fig, outdir, "summary_cumulative_discounted_cost")

    # 2) discounted cost by iteration
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    it_cost = np.arange(len(J1_hist))
    ax.plot(
        it_cost, J1_hist,
        color=COLOR_J1,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker="o",
        markersize=2.8,
        markerfacecolor="auto",
        markeredgewidth=0.45,
        label=r"$\mathcal{J}_1$",
    )
    ax.plot(
        it_cost, J2_hist,
        color=COLOR_J2,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker="s",
        markersize=2.8,
        markerfacecolor="auto",
        markeredgewidth=0.45,
        label=r"$\mathcal{J}_2$",
    )
    ax.set_title("Discounted cost by iteration", fontsize=12)
    ax.set_xlabel("Q-learning iteration", fontsize=10)
    ax.set_ylabel("Cost", fontsize=10)
    set_xaxis_from_data_start(ax, it_cost)
    apply_axis_style(ax)
    apply_legend_style(ax, loc="best")
    fig.tight_layout()
    save_figure(fig, outdir, "summary_discounted_cost_by_iteration")

    # 3) Player 1 gain trajectories
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    it = np.arange(K1_hist.shape[0])
    for j in range(K1_hist.shape[1]):
        y = K1_hist[:, j]
        y_ref = np.full_like(it, K1_c.ravel()[j], dtype=float)
        c = COMPONENT_COLORS[j % len(COMPONENT_COLORS)]
        ax.plot(
            it, y,
            color=c,
            linewidth=LINEWIDTH_MAIN,
            marker="o",
            markersize=2.6,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor="auto",
            markeredgewidth=0.45,
            label=rf"$K_{{1,{j+1}}}^Q$",
        )
        ax.plot(
            it, y_ref,
            color=c,
            linestyle="--",
            linewidth=LINEWIDTH_REF,
            markersize=2.4,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor="auto",
            markeredgewidth=0.45,
            alpha=0.95,
        )
        ax.fill_between(it, y_ref, y, color=c, alpha=0.10)
    ax.set_title("Player 1 gain trajectories", fontsize=12)
    ax.set_xlabel("Q-learning iteration", fontsize=10)
    ax.set_ylabel("Gain value", fontsize=10)
    set_xaxis_from_data_start(ax, it)
    set_k_yaxis_from_zero(ax)
    apply_dense_k_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc="lower right")
    fig.tight_layout()
    save_figure(fig, outdir, "summary_player1_gain_trajectories")

    # 4) Player 2 gain trajectories
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    it = np.arange(K2_hist.shape[0])
    for j in range(K2_hist.shape[1]):
        y = K2_hist[:, j]
        y_ref = np.full_like(it, K2_c.ravel()[j], dtype=float)
        c = COMPONENT_COLORS[j % len(COMPONENT_COLORS)]
        ax.plot(
            it, y,
            color=c,
            linewidth=LINEWIDTH_MAIN,
            marker="o",
            markersize=2.6,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor="auto",
            markeredgewidth=0.45,
            label=rf"$K_{{2,{j+1}}}^Q$",
        )
        ax.plot(
            it, y_ref,
            color=c,
            linestyle="--",
            linewidth=LINEWIDTH_REF,
            markersize=2.4,
            markevery=(0, max(1, len(it) // 8)),
            markerfacecolor="auto",
            markeredgewidth=0.45,
            alpha=0.95,
        )
        ax.fill_between(it, y_ref, y, color=c, alpha=0.10)
    ax.set_title("Player 2 gain trajectories", fontsize=12)
    ax.set_xlabel("Q-learning iteration", fontsize=10)
    ax.set_ylabel("Gain value", fontsize=10)
    set_xaxis_from_data_start(ax, it)
    set_k_yaxis_from_zero(ax)
    apply_dense_k_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc="lower right")
    fig.tight_layout()
    save_figure(fig, outdir, "summary_player2_gain_trajectories")

    # 5) pollution-state deviation
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for j in range(S_q.shape[1]):
        ax.plot(
            t_state, S_q[:, j],
            color=COMPONENT_COLORS[j],
            linewidth=LINEWIDTH_NONK_MAIN,
            marker="o",
            markersize=2.6,
            markevery=(0, max(1, len(t_state) // 10)),
            markerfacecolor="auto",
            markeredgewidth=0.45,
            label=rf"$S_{{{j+1}}}^Q$",
        )
    ax.axhline(0.0, color="#4B5563", linestyle=":", linewidth=0.9)
    ax.set_title("Pollution-state deviation", fontsize=12)
    ax.set_xlabel("Time step", fontsize=10)
    ax.set_ylabel("Deviation", fontsize=10)
    set_xaxis_from_data_start(ax, t_state)
    apply_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc="best")
    fig.tight_layout()
    save_figure(fig, outdir, "summary_pollution_state_deviation")

    # 6) actual pollution level
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for j in range(S_a.shape[1]):
        ax.plot(
            t_state, S_a[:, j],
            color=COMPONENT_COLORS[j],
            linewidth=LINEWIDTH_NONK_MAIN,
            marker="o",
            markersize=2.6,
            markevery=(0, max(1, len(t_state) // 10)),
            markerfacecolor="auto",
            markeredgewidth=0.45,
            label=rf"$(S_{{{j+1}}}^a)^Q$",
        )
        ref_line = np.full_like(t_state, S_star[j], dtype=float)
        ax.plot(
            t_state, ref_line,
            color=COMPONENT_COLORS[j],
            linestyle=":",
            linewidth=0.8,
            markersize=2.2,
            markevery=max(1, len(t_state) // 12),
            markerfacecolor="auto",
            markeredgewidth=0.45,
            alpha=0.8,
        )
    ax.set_title("Actual pollution level", fontsize=12)
    ax.set_xlabel("Time step", fontsize=10)
    ax.set_ylabel("Level", fontsize=10)
    set_xaxis_from_data_start(ax, t_state)
    apply_axis_style(ax)
    apply_legend_style(ax, ncol=2, loc="best")
    fig.tight_layout()
    save_figure(fig, outdir, "summary_actual_pollution_level")

    # 7) gain update norm
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    it_up = np.arange(1, len(update_norms) + 1)
    ax.semilogy(
        it_up,
        update_norms,
        color=COLOR_UPDATE,
        linewidth=LINEWIDTH_NONK_MAIN,
        marker="o",
        markersize=2.8,
        markerfacecolor="auto",
        markeredgewidth=0.45,
    )
    ax.set_title("Gain update norm", fontsize=12)
    ax.set_xlabel("Q-learning iteration", fontsize=10)
    ax.set_ylabel(r"$\|K^{j+1}-K^j\|$", fontsize=10)
    set_xaxis_from_data_start(ax, it_up)
    apply_axis_style(ax)
    fig.tight_layout()
    save_figure(fig, outdir, "summary_gain_update_norm")

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    outdir = ensure_dir(SCRIPT_DIR / "results_five_dim_pollution_unique_figures_with_titles")
    gamma = 0.94

    D, B1, B2, Q1, Q2, R1, R2 = build_experiment_matrices()
    n = D.shape[0]
    m1 = B1.shape[1]
    m2 = B2.shape[1]

    S_star = np.array([8.0, 8.4, 8.8, 9.2, 9.6], dtype=float)
    S0 = np.array([2.40, 1.55, 0.65, -0.55, -1.55], dtype=float)

    data = collect_offline_data(
        D, B1, B2,
        K1_behavior=np.zeros((m1, n)),
        K2_behavior=np.zeros((m2, n)),
        num_samples=16000,
        state_bound=2.30,
        exploration_std=0.65,
        seed=100,
    )

    lspi = lspi_two_player(data, Q1, Q2, R1, R2, gamma=gamma)
    ref = model_based_reference(D, B1, B2, Q1, Q2, R1, R2, gamma=gamma)

    K1_q = lspi["K1"]
    K2_q = lspi["K2"]
    K1_c = ref["K1"]
    K2_c = ref["K2"]

    F_q = D - B1 @ K1_q - B2 @ K2_q
    F_c = D - B1 @ K1_c - B2 @ K2_c

    horizon = 70
    sim_q = simulate_closed_loop(D, B1, B2, K1_q, K2_q, S0, horizon)
    sim_c = simulate_closed_loop(D, B1, B2, K1_c, K2_c, S0, horizon)

    J1_q, J2_q, J1_c, J2_c = plot_cumulative_cost(sim_q, sim_c, Q1, Q2, R1, R2, gamma, outdir)

    J1_hist, J2_hist = evaluate_cost_by_iteration(
        D, B1, B2, lspi["K1_hist"], lspi["K2_hist"], Q1, Q2, R1, R2, gamma, S0, horizon
    )

    # Save only one figure for each result type.
    # Kept for the paper:
    #   1) J_t_cumulative: cumulative cost over time under the final learned policy
    #   2) K_i_convergence: all gain components and model-based references
    #   3) S_t: closed-loop pollution-state deviation
    #   4) actual_pollution_level: actual pollution levels and targets
    #   5) gain_update_norm: norm of successive gain updates
    #   6) calJ_vs_iteration: total discounted cost across learning iterations
    #
    # Not saved, because they repeat the same information:
    #   - K_i_overlay repeats K_i_convergence
    #   - all_figures_summary repeats the individual figures
    #   - summary_* figures repeat the individual figures
    plot_gain_convergence(lspi["K1_hist"], lspi["K2_hist"], K1_c, K2_c, outdir)
    plot_state_trajectories(sim_q, sim_c, S_star, outdir, save_actual_level=True)
    plot_update_norm(lspi["update_norms"], outdir)
    plot_iteration_cost(J1_hist, J2_hist, outdir)

    gain_table = np.vstack([
        np.concatenate([K1_q.ravel(), K2_q.ravel()]),
        np.concatenate([K1_c.ravel(), K2_c.ravel()]),
    ])
    header = ",".join([f"K1_{j+1}" for j in range(n)] + [f"K2_{j+1}" for j in range(n)])
    np.savetxt(outdir / "learned_and_reference_gains.csv", gain_table,
               delimiter=",", header=header, comments="", fmt="%.10f")

    summary = []
    summary.append("Five-dimensional pollution-control LSPI experiment")
    summary.append("=" * 58)
    summary.append(f"Discount factor gamma = {gamma}")
    summary.append(f"Number of offline transition samples = {data['S'].shape[0]}")
    summary.append(f"State dimension n = {n}")
    summary.append(f"Control dimensions m1 = m2 = 1")
    summary.append("")
    summary.append("D checks:")
    summary.append(f"D row sums = {np.array2string(D.sum(axis=1), precision=10)}")
    summary.append(f"D is nonnegative = {bool(np.all(D >= -1e-14))}")
    summary.append(f"rho(D) = {spectral_radius(D):.10f}")
    summary.append("")
    summary.append("Learned Q-learning gains:")
    summary.append(f"K1^Q = {np.array2string(K1_q, precision=6)}")
    summary.append(f"K2^Q = {np.array2string(K2_q, precision=6)}")
    summary.append("")
    summary.append("Model-based reference gains:")
    summary.append(f"K1^C = {np.array2string(K1_c, precision=6)}")
    summary.append(f"K2^C = {np.array2string(K2_c, precision=6)}")
    summary.append("")
    summary.append("Gain errors:")
    summary.append(f"||K1^Q - K1^C||_F = {np.linalg.norm(K1_q - K1_c):.6e}")
    summary.append(f"||K2^Q - K2^C||_F = {np.linalg.norm(K2_q - K2_c):.6e}")
    summary.append("")
    summary.append("Closed-loop spectral radii:")
    summary.append(f"rho(D-B1K1^Q-B2K2^Q) = {spectral_radius(F_q):.10f}")
    summary.append(f"rho(D-B1K1^C-B2K2^C) = {spectral_radius(F_c):.10f}")
    summary.append("")
    summary.append("Final cumulative discounted costs:")
    summary.append(f"Q-learning policy: J1 = {J1_q:.6f}, J2 = {J2_q:.6f}")
    summary.append(f"Model-based policy: J1 = {J1_c:.6f}, J2 = {J2_c:.6f}")

    calJ1_diff = np.diff(J1_hist)
    calJ2_diff = np.diff(J2_hist)
    summary.append("")
    summary.append("Monotonicity checks:")
    summary.append(f"J1(t) cumulative is nondecreasing = {bool(np.all(np.diff(cumulative_discounted_cost(sim_q, Q1, Q2, R1, R2, gamma)[0]) >= -1e-12))}")
    summary.append(f"J2(t) cumulative is nondecreasing = {bool(np.all(np.diff(cumulative_discounted_cost(sim_q, Q1, Q2, R1, R2, gamma)[1]) >= -1e-12))}")
    summary.append(f"calJ1(iteration) is nonincreasing = {bool(np.all(calJ1_diff <= 1e-10))}")
    summary.append(f"calJ2(iteration) is nonincreasing = {bool(np.all(calJ2_diff <= 1e-10))}")

    summary.append("")
    summary.append("Saved figures without repeated versions:")
    for name in [
        "J_t_cumulative",
        "K_i_convergence",
        "S_t",
        "actual_pollution_level",
        "gain_update_norm",
        "calJ_vs_iteration",
    ]:
        summary.append(f"  - {name}.pdf / {name}.png")

    (outdir / "experiment_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))

    package_path = SCRIPT_DIR / "five_dim_pollution_lspi_unique_figures_with_actual_titles_package.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(Path(__file__), arcname=Path(__file__).name)
        for p in outdir.iterdir():
            zf.write(p, arcname=f"{outdir.name}/{p.name}")
    print(f"\nPackage saved to: {package_path}")

if __name__ == "__main__":
    main()
