import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


def solve_cutting_stock_cg(
    roll_width: int,
    item_lengths: np.ndarray,
    demands: np.ndarray,
    max_iters: int = 80,
    tol: float = 1e-6,
) -> dict:
  """Resuelve el 1D Cutting Stock Problem mediante Generación de Columnas (RMP + Pricing Knapsack)."""
  m = len(item_lengths)
  # Patrones iniciales triviales: un solo tipo de corte repetido por bobina
  patterns = []
  for i in range(m):
    pat = np.zeros(m, dtype=int)
    pat[i] = max(1, int(roll_width // item_lengths[i]))
    patterns.append(pat)

  A = np.column_stack(patterns).astype(float)
  lp_history = []
  rc_history = []

  for _ in range(max_iters):
    n_pat = A.shape[1]
    c = np.ones(n_pat, dtype=float)

    # RMP: min sum(x_j) s.a. A x >= demand, x >= 0
    res_rmp = linprog(
        c,
        A_ub=-A,
        b_ub=-demands.astype(float),
        bounds=(0, None),
        method="highs",
    )
    if not res_rmp.success:
      raise RuntimeError(f"RMP failed: {res_rmp.message}")

    lp_obj = float(res_rmp.fun)
    lp_history.append(lp_obj)

    # Variables duales pi_i >= 0 asociadas a las restricciones de demanda
    marginals = res_rmp.ineqlin.marginals
    duals = np.maximum(-marginals, 0.0)

    # Subproblema de precios (Knapsack): max sum(pi_i * a_i) s.a. sum(l_i * a_i) <= roll_width
    res_sub = milp(
        c=-duals,
        constraints=LinearConstraint(item_lengths.reshape(1, -1), lb=-np.inf, ub=roll_width),
        integrality=np.ones(m, dtype=int),
        bounds=Bounds(lb=0, ub=np.floor(roll_width / item_lengths)),
    )
    if not res_sub.success or res_sub.x is None:
      break

    new_pat = np.rint(res_sub.x).astype(int)
    reduced_cost = float(1.0 - np.dot(duals, new_pat))
    rc_history.append(reduced_cost)

    if reduced_cost >= -tol:
      break

    # Evitar columnas duplicadas
    if any(np.array_equal(new_pat, A[:, j].astype(int)) for j in range(A.shape[1])):
      break
    A = np.column_stack([A, new_pat.astype(float)])

  # Resolución entera final sobre las columnas generadas (IP restringido)
  n_final = A.shape[1]
  res_ip = milp(
      c=np.ones(n_final, dtype=float),
      constraints=LinearConstraint(A, lb=demands.astype(float), ub=np.inf),
      integrality=np.ones(n_final, dtype=int),
      bounds=Bounds(lb=0, ub=np.inf),
  )

  if res_ip.success and res_ip.x is not None:
    counts = np.rint(res_ip.x).astype(int)
  else:
    counts = np.ceil(res_rmp.x).astype(int)

  total_rolls = int(np.sum(counts))
  active_patterns = []
  total_used_len = 0
  for j, cnt in enumerate(counts):
    if cnt > 0:
      pat = A[:, j].astype(int)
      used = int(np.dot(pat, item_lengths))
      trim = int(roll_width - used)
      total_used_len += used * int(cnt)
      active_patterns.append({
          "pattern_id": f"P{j + 1}",
          "rolls_used": int(cnt),
          "counts": pat,
          "used_length": used,
          "trim_loss": trim,
      })

  total_capacity = total_rolls * roll_width
  demand_length = int(np.dot(item_lengths, demands))
  trim_loss_total = int(total_capacity - demand_length)
  utilization = 100.0 * demand_length / max(total_capacity, 1)

  return {
      "lp_bound": float(lp_history[-1]) if lp_history else 0.0,
      "lp_history": np.array(lp_history, dtype=float),
      "rc_history": np.array(rc_history, dtype=float),
      "n_columns_generated": int(n_final),
      "total_rolls": total_rolls,
      "active_patterns": active_patterns,
      "trim_loss_total": trim_loss_total,
      "utilization_pct": utilization,
  }
