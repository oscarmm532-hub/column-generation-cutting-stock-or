import numpy as np


def generate_cutting_instance(
    roll_width: int = 1000,
    n_item_types: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
  """Genera una instancia industrial de longitudes y demandas de corte."""
  rng = np.random.default_rng(seed)
  low = max(100, int(0.14 * roll_width))
  high = max(low + 50, int(0.58 * roll_width))
  lengths = np.sort(rng.choice(np.arange(low, high, 10), size=n_item_types, replace=False))[::-1]
  demands = rng.integers(12, 46, size=n_item_types)
  return lengths.astype(int), demands.astype(int)


def solve_first_fit_decreasing(
    roll_width: int,
    item_lengths: np.ndarray,
    demands: np.ndarray,
) -> dict:
  """Heurística baseline First-Fit Decreasing (FFD) sobre piezas expandidas."""
  pieces = []
  for length, qty in zip(item_lengths, demands):
    pieces.extend([int(length)] * int(qty))
  pieces.sort(reverse=True)

  bins_remaining = []
  for p in pieces:
    placed = False
    for idx in range(len(bins_remaining)):
      if bins_remaining[idx] >= p:
        bins_remaining[idx] -= p
        placed = True
        break
    if not placed:
      bins_remaining.append(roll_width - p)

  total_rolls = len(bins_remaining)
  demand_length = int(np.dot(item_lengths, demands))
  total_capacity = total_rolls * roll_width
  trim_loss_total = int(total_capacity - demand_length)
  utilization = 100.0 * demand_length / max(total_capacity, 1)

  return {
      "total_rolls": total_rolls,
      "trim_loss_total": trim_loss_total,
      "utilization_pct": utilization,
  }
