import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from cutting_benchmarks import generate_cutting_instance, solve_first_fit_decreasing
from cutting_stock_cg import solve_cutting_stock_cg

st.set_page_config(
    page_title="Column Generation Cutting Stock Lab",
    page_icon="📏",
    layout="wide",
)

st.title("📏 Column Generation Cutting Stock Optimizer")
st.markdown(
    "From-scratch **Column Generation** solver built with **Python**, **NumPy**, **SciPy (HiGHS LP/MILP)**,"
    " **Pandas**, **Matplotlib**, and **Streamlit** to minimize industrial roll waste vs. **First-Fit Decreasing (FFD)**."
)

with st.sidebar:
  st.header("Industrial Instance Controls")
  roll_width = st.slider("Master Roll Width (mm)", 600, 1600, 1000, 100)
  n_item_types = st.slider("Cut Length Types (m)", 5, 12, 8, 1)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

item_lengths, demands = generate_cutting_instance(
    roll_width=roll_width,
    n_item_types=n_item_types,
    seed=int(seed),
)
cg_res = solve_cutting_stock_cg(roll_width, item_lengths, demands)
ffd_res = solve_first_fit_decreasing(roll_width, item_lengths, demands)

rolls_saved = ffd_res["total_rolls"] - cg_res["total_rolls"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("CG Optimal Rolls", f"{cg_res['total_rolls']}", delta=f"{rolls_saved:+d} saved vs FFD")
m2.metric("LP Lower Bound", f"{cg_res['lp_bound']:.2f}", delta=f"{cg_res['n_columns_generated']} columns")
m3.metric("FFD Baseline Rolls", f"{ffd_res['total_rolls']}")
m4.metric("Material Utilization", f"{cg_res['utilization_pct']:.2f}%", delta=f"{cg_res['utilization_pct'] - ffd_res['utilization_pct']:+.2f}%")

col_lp, col_bar = st.columns([1.05, 1.15])

with col_lp:
  st.subheader("1. Column Generation LP Bound Convergence")
  fig1, ax1 = plt.subplots(figsize=(6.0, 4.3), dpi=120)
  iters = np.arange(1, len(cg_res["lp_history"]) + 1)
  ax1.plot(iters, cg_res["lp_history"], marker="o", markersize=4.5, linewidth=2.2, color="#2563eb", label="RMP LP Objective")
  ax1.axhline(cg_res["total_rolls"], color="#10b981", linestyle="--", linewidth=1.8, label=f"CG Integer Plan ({cg_res['total_rolls']})")
  ax1.axhline(ffd_res["total_rolls"], color="#dc2626", linestyle=":", linewidth=1.8, label=f"FFD Baseline ({ffd_res['total_rolls']})")
  ax1.set_xlabel("Column Generation Iteration")
  ax1.set_ylabel("Master Rolls Required")
  ax1.set_title("LP Relaxation Bound vs. Integer Solutions", fontsize=10.1, fontweight="bold")
  ax1.legend(fontsize=8.0, loc="upper right")
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.14)
  st.pyplot(fig1)
  plt.close(fig1)

with col_bar:
  st.subheader("2. Cutting Pattern Layout & Trim Loss")
  active = sorted(cg_res["active_patterns"], key=lambda p: p["rolls_used"], reverse=True)[:10]
  fig2, ax2 = plt.subplots(figsize=(6.6, 4.3), dpi=120)
  y_pos = np.arange(len(active))
  used_vals = np.array([p["used_length"] for p in active])
  trim_vals = np.array([p["trim_loss"] for p in active])
  labels = [f"{p['pattern_id']} (x{p['rolls_used']})" for p in active]

  ax2.barh(y_pos, used_vals, color="#2563eb", label="Used Material (mm)")
  ax2.barh(y_pos, trim_vals, left=used_vals, color="#ef4444", alpha=0.82, label="Trim Loss / Waste (mm)")
  ax2.set_yticks(y_pos)
  ax2.set_yticklabels(labels, fontsize=8.3)
  ax2.invert_yaxis()
  ax2.set_xlabel("Roll Width (mm)")
  ax2.set_xlim(0, roll_width * 1.04)
  ax2.set_title("Top Active Cutting Patterns (Used vs. Waste)", fontsize=10.1, fontweight="bold")
  ax2.legend(fontsize=8.0, loc="lower right")
  ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
  fig2.subplots_adjust(left=0.20, right=0.97, top=0.90, bottom=0.14)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Active Cutting Plan Table")
rows = []
for p in cg_res["active_patterns"]:
  combo = ", ".join(
      f"{cnt}×{length}mm"
      for cnt, length in zip(p["counts"], item_lengths)
      if cnt > 0
  )
  rows.append({
      "Pattern": p["pattern_id"],
      "Rolls Used": p["rolls_used"],
      "Cuts per Roll": combo,
      "Used Length (mm)": p["used_length"],
      "Trim Loss (mm)": p["trim_loss"],
  })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
