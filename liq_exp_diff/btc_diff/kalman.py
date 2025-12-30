from __future__ import annotations

import numpy as np
from typing import Optional, Tuple


def student_t_local_level_kalman(
    y: np.ndarray,
    q: float = 0.001,
    r: float = 1.0,
    nu: float = 5.0,
    P0: float = 1.0,
    x0: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Local-level filter with Student-t measurement noise.

    Model:
      x_t = x_{t-1} + w_t,   w_t ~ N(0, q)
      y_t = x_t + v_t,       v_t ~ t_nu(0, r)

    Robust update:
      s2 = innov^2 / (P_pred + r)
      w  = (nu+1) / (nu + s2)
      r_eff = r / w

    Returns:
      x (filtered state), P (state variance), w (robust weight per step)
    """
    y = np.asarray(y, dtype=float)
    n = int(y.shape[0])
    if n == 0:
        raise ValueError("y is empty")
    if q < 0:
        raise ValueError("q must be >= 0")
    if r <= 0:
        raise ValueError("r must be > 0")
    if nu <= 2:
        raise ValueError("nu should be > 2 (typical: 3..20)")

    x = np.zeros(n, dtype=float)
    P = np.zeros(n, dtype=float)
    w = np.zeros(n, dtype=float)

    x_prev = float(y[0]) if x0 is None else float(x0)
    P_prev = float(P0)

    for t in range(n):
        x_pred = x_prev
        P_pred = P_prev + q

        innov = y[t] - x_pred
        S = P_pred + r
        if S <= 1e-18:
            S = 1e-18

        s2 = (innov * innov) / S
        weight = (nu + 1.0) / (nu + s2)
        r_eff = r / weight

        S_eff = P_pred + r_eff
        K = P_pred / S_eff

        x_new = x_pred + K * innov
        P_new = (1.0 - K) * P_pred

        x[t] = x_new
        P[t] = P_new
        w[t] = weight

        x_prev, P_prev = x_new, P_new

    return x, P, w
