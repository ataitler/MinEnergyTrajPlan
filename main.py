import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, Callable

from scipy.integrate import solve_ivp
from scipy.optimize import minimize, minimize_scalar
import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# MATLAB-exact helper: clip.m
# -------------------------------------------------------------------

def clip(v: np.ndarray, bound: float) -> np.ndarray:
    """
    Exact MATLAB equivalent of clip.m:

        u = v;
        index = find(abs(v) > bound);
        u(index) = abs(v(index))./v(index)*bound;

    i.e. saturate to +/- bound using sign(v) only where |v| > bound.
    """
    v = np.asarray(v, dtype=float)
    u = v.copy()
    mask = np.abs(v) > bound
    # abs(v)/v is sign(v) for nonzero v; mask prevents v==0 cases.
    u[mask] = (np.abs(v[mask]) / v[mask]) * bound
    return u


def control_energy(t: np.ndarray, u: np.ndarray) -> float:
    """
    Approximate ∫ u(t)^2 dt using nonuniform time steps
    (matches the MATLAB logic with d(i) = t(i+1)-t(i), d(end)=d(end-1)).
    """
    t = np.asarray(t, dtype=float)
    u = np.asarray(u, dtype=float)
    if len(t) < 2:
        return 0.0
    dt = np.diff(t)
    dt = np.concatenate([dt, [dt[-1]]])  # last equals previous
    return float(np.sum(dt * u**2))


# -------------------------------------------------------------------
# Dynamics (odefcn_simple.m, odefcn.m)
# -------------------------------------------------------------------

def odefcn_simple(t: float, y: np.ndarray) -> np.ndarray:
    """
    MATLAB: odefcn_simple.m
    dy(1) = y(2)
    dy(2) = 0
    dy(3) = 0
    """
    dy = np.zeros(3)
    dy[0] = y[1]
    dy[1] = 0.0
    dy[2] = 0.0
    return dy


def odefcn(t: float, y: np.ndarray, U: float, k: float, a: float, P1: float) -> np.ndarray:
    """
    MATLAB: odefcn.m
    dy(1) = y(2)
    dy(2) = clip(y(3)/a,U) - k/2*y(2)^2
    dy(3) = -P1 + k*y(3)*y(2)
    """
    dy = np.zeros(3)
    u = clip(np.array([y[2] / a]), U)[0]
    dy[0] = y[1]
    dy[1] = u - 0.5 * k * y[1]**2
    dy[2] = -P1 + k * y[2] * y[1]
    return dy


# -------------------------------------------------------------------
# MATLAB-exact event: diff_event_func.m
# -------------------------------------------------------------------

def make_diff_event_func(bound: float) -> Callable[[float, np.ndarray], float]:
    """
    Exact MATLAB equivalent of diff_event_func(t,y,bound):
        value = y(2) - bound;
        isterminal = 1;
        direction = 0;
    """
    def event(t: float, y: np.ndarray) -> float:
        return y[1] - bound  # y(2) in MATLAB -> y[1] in Python

    event.terminal = True
    event.direction = 0.0
    return event


# -------------------------------------------------------------------
# Integrator (Integrate.m)
# -------------------------------------------------------------------

def integrate(
    y0: np.ndarray,
    T: float,
    T0: float,
    P1: float,
    U: float,
    k: float,
    a: float,
    cond: np.ndarray,
    forward: int,
    simple: int,
    tf: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Python equivalent of MATLAB Integrate.m

    Returns: x1, x2, p2, u, t
    """
    y0 = np.asarray(y0, dtype=float)
    cond = np.asarray(cond, dtype=float)

    # Time span logic
    if simple == 1:
        t0, t1 = T0, T + T0
    elif forward == 1:
        t0, t1 = T0, T + T0
    else:
        # backward integration
        t0, t1 = T + T0, T0

    # When forward==1 and tf is specified: override t1
    if forward == 1 and tf is not None:
        t1 = tf + T0

    step = 1e-2

    # Solve ODE
    if simple == 1:
        sol = solve_ivp(
            fun=lambda t, y: odefcn_simple(t, y),
            t_span=(t0, t1),
            y0=y0,
            max_step=step,
            rtol=1e-5,
            atol=1e-5,
        )
    else:
        if tf is None:
            # MATLAB uses event diff_event_func(t,y,cond(2))
            event_fun = make_diff_event_func(cond[1])
            sol = solve_ivp(
                fun=lambda t, y: odefcn(t, y, U, k, a, P1),
                t_span=(t0, t1),
                y0=y0,
                max_step=step,
                rtol=1e-5,
                atol=1e-5,
                events=event_fun,
            )
        else:
            sol = solve_ivp(
                fun=lambda t, y: odefcn(t, y, U, k, a, P1),
                t_span=(t0, t1),
                y0=y0,
                max_step=step,
                rtol=1e-5,
                atol=1e-5,
            )

    t = sol.t
    y = sol.y.T  # shape (N, 3)

    if simple == 1:
        x1 = y[:, 0]
        x2 = y[:, 1]
        p2 = y[:, 2]
        u = clip(p2 / a, U)

    elif forward == 1:
        # forward integration
        if tf is None:
            res = cond[0] - y[-1, 0]
        else:
            res = 0.0
        x1 = y[:, 0] + res
        x2 = y[:, 1]
        p2 = y[:, 2]
        u = clip(p2 / a, U)

    else:
        # backward integration output flipped
        res = cond[0] - y[-1, 0]
        x1 = np.flipud(y[:, 0]) + res
        x2 = np.flipud(y[:, 1])
        p2 = np.flipud(y[:, 2])
        t = np.flipud(t) - t[-1]
        u = clip(p2 / a, U)

    return x1, x2, p2, u, t


# -------------------------------------------------------------------
# Cost functions (unconstraint_cost_energy.m, constraint_cost_energy.m)
# -------------------------------------------------------------------

def unconstraint_cost_energy(
    P: np.ndarray,
    T: float,
    U: float,
    k: float,
    a: float,
    X0: np.ndarray,
    Xf: np.ndarray,
    tf: float,
) -> float:
    """
    MATLAB: unconstraint_cost_energy.m
    P is a 2-vector [v_bar, C] in the original code.
    """
    P = np.asarray(P, dtype=float)
    X0 = np.asarray(X0, dtype=float)
    Xf = np.asarray(Xf, dtype=float)

    P1 = P[1] / P[0] + (k**2 / 8.0) * P[0] ** 3
    y0 = np.array([0.0, P[0], 0.5 * k * P[0] ** 2])

    # Backward
    x1_1, x2_1, p2_1, u_1, t_1 = integrate(
        y0, tf, 0.0, P1, U, k, a, X0, forward=0, simple=0
    )

    if t_1[-1] >= tf:
        x_end = np.array([x1_1[-1], x2_1[-1]])
    else:
        # Forward (remaining time)
        y0_fwd = np.array([x1_1[-1], x2_1[-1], p2_1[-1]])
        x1_2, x2_2, p2_2, u_2, t_2 = integrate(
            y0_fwd, tf, 0.0, P1, U, k, a, X0, forward=1, simple=0, tf=tf - t_1[-1]
        )
        x_end = np.array([x1_2[-1], x2_2[-1]])

    cost = (x_end[0] - Xf[0]) ** 2 + (x_end[1] - Xf[1]) ** 2
    return float(cost)


def constraint_cost_energy(
    P1: float,
    V: float,
    U: float,
    k: float,
    a: float,
    X0: np.ndarray,
    Xf: np.ndarray,
    tf: float,
) -> float:
    """
    MATLAB: constraint_cost_energy.m
    """
    X0 = np.asarray(X0, dtype=float)
    Xf = np.asarray(Xf, dtype=float)

    y0 = np.array([0.0, V, 0.5 * k * V ** 2])

    # backward
    x1_1, x2_1, _, _, t_1 = integrate(
        y0, tf, 0.0, P1, U, k, a, X0, forward=0, simple=0
    )

    if t_1[-1] >= tf:
        x_end = np.array([x1_1[-1], x2_1[-1]])
    else:
        # forward segment
        x1_3, x2_3, _, _, t_3 = integrate(
            y0, tf - t_1[-1], 0.0, P1, U, k, a, X0, forward=1, simple=0
        )
        x1_3 = x1_3 - x1_3[0]

        if (t_1[-1] + t_3[-1]) >= tf:
            x_end = np.array([x1_1[-1] + x1_3[-1], x2_3[-1]])
        else:
            # middle (simple)
            t2 = tf - (t_1[-1] + t_3[-1])
            T0 = t_1[-1]
            y0_mid = np.array([x1_1[-1], y0[1], 0.0])
            x1_2, x2_2, _, _, t_2 = integrate(
                y0_mid, t2, T0, P1, U, k, a, Xf, forward=1, simple=1
            )
            x1_3 = x1_3 + x1_2[-1]
            x_end = np.array([x1_3[-1], x2_3[-1]])

    w1 = 100.0
    w2 = 1.0
    cost = w1 * (x_end[0] - Xf[0]) ** 2 + w2 * (x_end[1] - Xf[1]) ** 2
    return float(cost)


# -------------------------------------------------------------------
# Visualization (replacement for visualize_ax)
# -------------------------------------------------------------------

def visualize_ax(t, x1, x2, u, title="Min-energy trajectory"):
    t = np.asarray(t)
    x1 = np.asarray(x1)
    x2 = np.asarray(x2)
    u = np.asarray(u)

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(8, 8))

    ax[0].plot(t, x1)
    ax[0].set_ylabel("x1 (position)")
    ax[0].grid(True)

    ax[1].plot(t, x2)
    ax[1].set_ylabel("x2 (velocity)")
    ax[1].grid(True)

    ax[2].plot(t, u)
    ax[2].set_ylabel("u (control)")
    ax[2].set_xlabel("t")
    ax[2].grid(True)

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


# -------------------------------------------------------------------
# Main routine translating main_e.m
# -------------------------------------------------------------------

@dataclass
class TrajectoryResult:
    t: np.ndarray
    x1: np.ndarray
    x2: np.ndarray
    u: np.ndarray
    cost: float
    P: np.ndarray
    P1_constrained: Optional[float]


def compute_min_energy_trajectory() -> TrajectoryResult:
    # Parameters (from main_e.m)
    k = 0.05
    a = 1.0
    V_bar = np.sqrt(np.sqrt(8.0 / 3.0 / (k**2)))
    V = 20.0
    U = 10.0
    V = min(np.sqrt(2.0 * U / k), V)

    X0 = np.array([0.0, 0.0])
    Xf = np.array([20.0, 0.0])

    tf = 5.0
    T = 20.0
    dt = 1e-4

    c = 100.0
    P0 = np.array([V_bar, c])

    # --- First: unconstrained optimization over P (2D) ---

    def cost_unconstrained(P):
        return unconstraint_cost_energy(P, T, U, k, a, X0, Xf, tf)

    bounds = [(-np.inf, np.inf), (0.0, np.inf)]

    res_uncon = minimize(
        cost_unconstrained,
        P0,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 1_000, "xtol": 1e-6, "ftol": 1e-7},
    )
    P = res_uncon.x

    # Decide regime
    costu_parts = []
    P1_constrained = None

    # Case 1: unconstrained velocity
    if P[0] < V:
        P1 = P[1] / P[0] + (k**2 / 8.0) * P[0] ** 3
        y0 = np.array([0.0, P[0], 0.5 * k * P[0] ** 2])

        # First segment (backward)
        x1_1, x2_1, p2_1, u_1, t_1 = integrate(
            y0, tf, 0.0, P1, U, k, a, X0, forward=0, simple=0
        )
        costu_parts.append(control_energy(t_1, u_1))

        # Third segment (forward, remaining time)
        y0_3 = np.array([x1_1[-1], x2_1[-1], p2_1[-1]])
        x1_3, x2_3, p2_3, u_3, t_3 = integrate(
            y0_3, T, 0.0, P1, U, k, a, Xf, forward=1, simple=0, tf=tf - t_1[-1]
        )
        costu_parts.append(control_energy(t_3, u_3))

        # Concatenate
        t_3_shifted = t_3 + t_1[-1]
        t = np.concatenate([t_1, t_3_shifted])
        x1 = np.concatenate([x1_1, x1_3])
        x2 = np.concatenate([x2_1, x2_3])
        u = np.concatenate([u_1, u_3])

    # Case 2: velocity-constrained
    else:
        # Optimize scalar P1
        def cost_constrained(P1_scalar: float) -> float:
            return constraint_cost_energy(P1_scalar, V, U, k, a, X0, Xf, tf)

        res_con = minimize_scalar(
            cost_constrained,
            bounds=(0.0, 10_000.0),
            method="bounded",
            options={"xatol": 1e-6, "maxiter": 1_000},
        )
        P1 = float(res_con.x)
        P1_constrained = P1

        y0 = np.array([0.0, V, 0.5 * k * V ** 2])

        # First segment
        x1_1, x2_1, p2_1, u_1, t_1 = integrate(
            y0, tf, 0.0, P1, U, k, a, X0, forward=0, simple=0
        )
        costu_parts.append(control_energy(t_1, u_1))

        # Third segment
        x1_3, x2_3, p2_3, u_3, t_3 = integrate(
            y0, tf - t_1[-1], 0.0, P1, U, k, a, Xf, forward=1, simple=0
        )
        x1_3 = x1_3 - x1_3[0]
        costu_parts.append(control_energy(t_3, u_3))

        # Middle segment if needed
        t2 = tf - (t_1[-1] + t_3[-1])
        if t2 > 0:
            y0_mid = np.array([x1_1[-1], V, y0[2]])
            T0 = t_1[-1] + dt
            x1_2, x2_2, p2_2, u_2, t_2 = integrate(
                y0_mid, t2, T0, P1, U, k, a, Xf, forward=1, simple=1
            )
            costu_parts.append(control_energy(t_2, u_2))

            # concatenate
            t_2_shift = t_2
            t_3_shift = t_3 + (t_1[-1] + t2)

            x1 = np.concatenate([x1_1, x1_2, x1_2[-1] + x1_3])
            x2 = np.concatenate([x2_1, x2_2, x2_3])
            t = np.concatenate([t_1, t_2_shift, t_3_shift])
            u = np.concatenate([u_1, u_2, u_3])
        else:
            t_3_shift = t_3 + (t_1[-1] + t2)
            x1 = np.concatenate([x1_1, x1_1[-1] + x1_3])
            x2 = np.concatenate([x2_1, x2_3])
            t = np.concatenate([t_1, t_3_shift])
            u = np.concatenate([u_1, u_3])

    cost = 0.5 * sum(costu_parts)

    visualize_ax(t, x1, x2, u, title="Minimum-energy trajectory")

    return TrajectoryResult(
        t=np.asarray(t),
        x1=np.asarray(x1),
        x2=np.asarray(x2),
        u=np.asarray(u),
        cost=float(cost),
        P=np.asarray(P),
        P1_constrained=P1_constrained,
    )


if __name__ == "__main__":
    result = compute_min_energy_trajectory()
    print("Final cost:", result.cost)
    print("Optimized P:", result.P)
    print("Constrained P1 (if used):", result.P1_constrained)

