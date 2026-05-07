
import numpy as np
import matplotlib.pyplot as plt

from lab3_state_space import build_state_space
from lab4_lqr import lqr

def matrix_exp(A, terms=20):
    norm = np.linalg.norm(A, ord=np.inf)
    s = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 1.0 else 0
    A_scaled = A / (2 ** s)

    n = A.shape[0]
    E = np.eye(n)
    term = np.eye(n)
    for k in range(1, terms + 1):
        term = term @ A_scaled / k
        E = E + term

    for _ in range(s):
        E = E @ E
    return E


def cont2discrete_zoh(A, B, dt):

    n = A.shape[0]
    m = B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    Md = matrix_exp(M * dt)
    Ad = Md[:n, :n]
    Bd = Md[:n, n:]
    return Ad, Bd


class KalmanFilter:

    def __init__(self, Ad, Bd, Cd, Q, R, x0, P0):
        self.Ad = Ad
        self.Bd = Bd
        self.Cd = Cd
        self.Q = Q
        self.R = R
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()

    def predict(self, u):
        u_vec = np.atleast_1d(u).astype(float)
        self.x = self.Ad @ self.x + (self.Bd @ u_vec).ravel()
        self.P = self.Ad @ self.P @ self.Ad.T + self.Q

    def update(self, y):
        y = np.asarray(y, dtype=float).ravel()
        S = self.Cd @ self.P @ self.Cd.T + self.R
        K = self.P @ self.Cd.T @ np.linalg.inv(S)
        innov = y - self.Cd @ self.x
        self.x = self.x + K @ innov
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.Cd) @ self.P
        return K


def simulate_with_kalman(Ad, Bd, Cd,
                         Q_true, R_true,
                         Q_filter, R_filter,
                         K_lqr, x0_true, x0_hat, P0,
                         t_end=10.0, dt=0.01, seed=0):

    rng = np.random.default_rng(seed)
    n_steps = int(round(t_end / dt)) + 1
    n = Ad.shape[0]
    p = Cd.shape[0]

    X_true = np.zeros((n, n_steps))
    X_hat  = np.zeros((n, n_steps))
    Y_meas = np.zeros((p, n_steps))
    U      = np.zeros(n_steps)
    trP    = np.zeros(n_steps)

    X_true[:, 0] = x0_true
    kf = KalmanFilter(Ad, Bd, Cd, Q_filter, R_filter, x0_hat, P0)
    X_hat[:, 0] = kf.x
    trP[0] = np.trace(kf.P)

    L  = np.linalg.cholesky(Q_true + 1e-12 * np.eye(n))
    Lr = np.linalg.cholesky(R_true + 1e-12 * np.eye(p))
    K_row = np.asarray(K_lqr).reshape(-1)

    v0 = Lr @ rng.standard_normal(p)
    Y_meas[:, 0] = Cd @ X_true[:, 0] + v0

    for k in range(n_steps - 1):
        u = -float(K_row @ kf.x)
        U[k] = u

        w = L @ rng.standard_normal(n)
        X_true[:, k + 1] = Ad @ X_true[:, k] + (Bd.ravel() * u) + w

        v = Lr @ rng.standard_normal(p)
        Y_meas[:, k + 1] = Cd @ X_true[:, k + 1] + v

        kf.predict(u)
        kf.update(Y_meas[:, k + 1])
        X_hat[:, k + 1] = kf.x
        trP[k + 1] = np.trace(kf.P)

    U[-1] = -float(K_row @ kf.x)
    t = np.linspace(0.0, t_end, n_steps)
    return t, X_true, X_hat, Y_meas, U, trP


def rmse_per_state(X_true, X_hat):
    err = X_true - X_hat
    return np.sqrt(np.mean(err ** 2, axis=1))



STATE_NAMES = ["x [m]", "v [m/s]", r"$\theta$ [deg]", r"$\omega$ [deg/s]"]
STATE_SCALE = [1.0, 1.0, 180.0 / np.pi, 180.0 / np.pi]


def plot_true_vs_estimate(t, X_true, X_hat, Y_meas, title):
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for i in range(4):
        s = STATE_SCALE[i]
        axes[i].plot(t, X_true[i] * s, "k-", lw=1.5, label="справжнє")
        axes[i].plot(t, X_hat[i]  * s, "C0--", lw=1.2, label="оцінка KF")
        if i == 0:  # x вимірюється
            axes[i].plot(t, Y_meas[0] * s, "C3.", ms=2, alpha=0.4, label="вимірювання")
        if i == 2:  # theta вимірюється
            axes[i].plot(t, Y_meas[1] * s, "C3.", ms=2, alpha=0.4, label="вимірювання")
        axes[i].set_ylabel(STATE_NAMES[i])
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("t [s]")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_error_and_trace(t, X_true, X_hat, trP, title):
    err = X_true - X_hat
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for i in range(4):
        axes[0].plot(t, err[i] * STATE_SCALE[i], label=STATE_NAMES[i])
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_ylabel("Похибка $x_{true} - \\hat{x}$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)

    # |error| running average
    abs_err = np.abs(err) * np.array(STATE_SCALE)[:, None]
    for i in range(4):
        axes[1].plot(t, abs_err[i], label=STATE_NAMES[i])
    axes[1].set_ylabel("|похибка|")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3, which="both")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t, trP, "C2-")
    axes[2].set_ylabel("Tr(P)")
    axes[2].set_xlabel("t [s]")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    M, m, l, b, c = 1.0, 0.3, 1.0, 0.1, 0.05
    A, B, C = build_state_space(M, m, l, b, c)

    x_max, v_max = 0.5, 1.0
    theta_max, omega_max = np.deg2rad(10.0), 1.0
    u_max = 20.0
    Q_lqr = np.diag([1.0 / x_max**2, 1.0 / v_max**2,
                     1.0 / theta_max**2, 1.0 / omega_max**2])
    R_lqr = np.array([[1.0 / u_max**2]])
    K_lqr, _ = lqr(A, B, Q_lqr, R_lqr)

    dt = 0.01
    Ad, Bd = cont2discrete_zoh(A, B, dt)
    Cd = C  

    print("=" * 60)
    print("ZOH-дискретизація, dt =", dt)
    print("=" * 60)
    with np.printoptions(precision=4, suppress=True):
        print("A_d =\n", Ad, "\n")
        print("B_d =\n", Bd, "\n")
        print("C_d =\n", Cd, "\n")

    eigs_d = np.linalg.eigvals(Ad)
    print("Власні значення A_d:", np.round(eigs_d, 4))
    print("|lambda| =", np.round(np.abs(eigs_d), 4))
    print("(нестабільні режими: |λ| > 1 — це нормально для непокерованого маятника)\n")

    Q_psd = np.diag([0.01, 0.01, 0.05, 0.05])
    R_psd = np.diag([0.1, 0.5])
    Q_true = Q_psd * dt       
    R_true = R_psd               


    x0_true = np.array([0.0, 0.0, np.deg2rad(5.0), 0.0])  # θ(0) = 5°
    x0_hat  = np.zeros(4)                                
    P0      = np.eye(4)                                 

    t, X_true, X_hat, Y_meas, U, trP = simulate_with_kalman(
        Ad, Bd, Cd,
        Q_true, R_true,
        Q_true, R_true,
        K_lqr, x0_true, x0_hat, P0,
        t_end=10.0, dt=dt, seed=42,
    )

    rmse = rmse_per_state(X_true, X_hat)
    print("=" * 60)
    print(f"Базова конфігурація (filter tuned to truth)")
    print(f"  Q_true (per-step) = diag{np.diag(Q_true).round(5).tolist()}")
    print(f"  R_true            = diag{np.diag(R_true).round(5).tolist()}")
    print("=" * 60)
    print(f"RMSE: x = {rmse[0]:.4f} м, v = {rmse[1]:.4f} м/с, "
          f"θ = {np.rad2deg(rmse[2]):.4f}°, ω = {np.rad2deg(rmse[3]):.4f}°/с")
    print(f"Tr(P) у кінці = {trP[-1]:.4f} (на старті {trP[0]:.4f})\n")

    plot_true_vs_estimate(t, X_true, X_hat, Y_meas,
                          "KF: справжні / зашумлені вимірювання / оцінки")
    plot_error_and_trace(t, X_true, X_hat, trP,
                         "KF: похибка оцінки та Tr(P)")

    print("=" * 60)
    print("Експерименти з різними налаштуваннями Q_filter, R_filter")
    print("(істинні Q_true, R_true фіксовані — варіюємо лише гіперпараметри фільтра)")
    print("=" * 60)

    configs = [
        ("Q_f = Q_true, R_f = R_true (оптимально)", Q_true,         R_true),
        ("Q_f × 10   (фільтр думає, що модель гірша)",  Q_true * 10.0,  R_true),
        ("Q_f × 0.1  (фільтр надміру довіряє моделі)",  Q_true * 0.1,   R_true),
        ("R_f × 10   (фільтр думає, що сенсори гірші)",  Q_true,         R_true * 10.0),
        ("R_f × 0.1  (фільтр надміру довіряє сенсорам)", Q_true,         R_true * 0.1),
    ]

    rows = []
    fig_sweep, axes_sweep = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for label, Qf, Rf in configs:
        t, X_true, X_hat, Y_meas, U, trP = simulate_with_kalman(
            Ad, Bd, Cd,
            Q_true, R_true,
            Qf, Rf,
            K_lqr, x0_true, x0_hat, P0,
            t_end=10.0, dt=dt, seed=42,
        )
        r = rmse_per_state(X_true, X_hat)
        rows.append((label, r[0], r[1], r[2], r[3], trP[-1]))
        axes_sweep[0].plot(t, np.rad2deg(X_true[2] - X_hat[2]), label=label, lw=1.0)
        axes_sweep[1].plot(t, trP, label=label, lw=1.0)

    axes_sweep[0].set_ylabel(r"похибка $\theta$ [deg]")
    axes_sweep[0].grid(True, alpha=0.3)
    axes_sweep[0].legend(fontsize=8, loc="upper right")
    axes_sweep[0].axhline(0, color="k", lw=0.5)
    axes_sweep[1].set_ylabel("Tr(P)")
    axes_sweep[1].set_xlabel("t [s]")
    axes_sweep[1].grid(True, alpha=0.3)
    axes_sweep[1].legend(fontsize=8, loc="upper right")
    fig_sweep.suptitle("Налаштування фільтра: похибка по θ та Tr(P)")
    fig_sweep.tight_layout()


    print(f"{'config':<48} {'x[m]':>8} {'v[m/s]':>9} {'θ[deg]':>8} {'ω[deg/s]':>10} {'Tr(P)':>9}")
    print("-" * 98)
    for label, rx, rv, rth, rom, trp_end in rows:
        print(f"{label:<48} {rx:>8.4f} {rv:>9.4f} "
              f"{np.rad2deg(rth):>8.4f} {np.rad2deg(rom):>10.4f} {trp_end:>9.4f}")
    print()

    print("Спостереження:")
    print(" • Q_f ↑ → фільтр менше довіряє моделі, ваги Калмана K зростають —")
    print("   оцінка швидше реагує, але переймає більше шуму вимірювань.")
    print(" • Q_f ↓ → фільтр сильно довіряє моделі — оцінка глаткіша,")
    print("   але «відстає» при реальних збуреннях.")
    print(" • R_f ↑ / ↓ дає симетричний ефект: збільшення R_f ≈ зменшенню Q_f.")
    print(" • Найменший RMSE — коли Q_f, R_f ≈ справжнім, що підтверджує оптимальність KF.")
    print(" • Tr(P) виходить на стаціонарне значення → це steady-state KF.")

    if plt.get_backend().lower() != "agg":
        plt.show()
