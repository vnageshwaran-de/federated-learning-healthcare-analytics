"""Generate the four chapter figures from the real experiment outputs.
Figures are designed to remain legible in grayscale (IGI prints B&W): every
series is distinguished by marker AND line style, not color alone. Saved at
300 DPI as both PNG (for embedding) and TIF (for separate submission)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans",
                     "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "figure.dpi": 300})

res = json.load(open("fl_results.json"))
curves = json.load(open("fl_curves.json"))
LABELS = {"fedavg": "FedAvg", "fedprox": "FedProx", "scaffold": "SCAFFOLD",
          "fednova": "FedNova", "fedadam": "FedAdam (adaptive)"}
# grayscale-safe: distinct color + line style + marker for each method
STYLE = {
    "fedavg":  dict(color="#1f77b4", ls="-",  marker="o"),
    "fedprox": dict(color="#d62728", ls="--", marker="s"),
    "scaffold":dict(color="#2ca02c", ls="-.", marker="^"),
    "fednova": dict(color="#9467bd", ls=":",  marker="D"),
    "fedadam": dict(color="#000000", ls=(0, (3, 1, 1, 1)), marker="v"),
}

import os
def save(fig, name):
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/" + name + ".png", bbox_inches="tight")
    fig.savefig("figures/" + name + ".tif", bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

# ---------------- Figure 1: taxonomy schematic ----------------
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.text(5, 9.4, "Federated Learning for Healthcare: A Three-Axis Design Space",
        ha="center", fontsize=12, fontweight="bold")

def box(x, y, w, h, title, items, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                 linewidth=1.4, edgecolor=color, facecolor=color + "22"))
    ax.text(x + w / 2, y + h - 0.35, title, ha="center", fontweight="bold",
            fontsize=10.5, color=color)
    for i, it in enumerate(items):
        ax.text(x + 0.2, y + h - 0.85 - i * 0.5, "• " + it, fontsize=9, va="top")

box(0.4, 5.0, 3.0, 3.4, "A. Architecture",
    ["Centralized aggregator", "Hierarchical / edge", "Decentralized P2P"], "#1f4e79")
box(3.6, 5.0, 3.0, 3.4, "B. Data partitioning",
    ["Horizontal", "Vertical", "Federated transfer"], "#205020")
box(6.8, 5.0, 2.9, 3.4, "C. Aggregation",
    ["FedAvg", "FedProx", "SCAFFOLD", "FedNova", "Adaptive (FedAdam)"], "#7a3c00")
box(2.0, 0.5, 6.0, 2.9, "Cross-cutting: confidentiality layer",
    ["Secure aggregation (SMPC)  ·  Differential privacy",
     "Homomorphic encryption  ·  Trusted execution",
     "Composable with any choice on axes A–C"], "#4b2e83")
for x0 in (3.0, 5.0, 7.0):
    ax.add_patch(FancyArrowPatch((x0, 5.0), (x0, 3.5), arrowstyle="-|>",
                 mutation_scale=12, color="#444", linewidth=1.1))
ax.text(5, 4.05, "A deployment selects one option per axis; the axes are independent.",
        ha="center", fontsize=8.5, style="italic", color="#333")
save(fig, "fig1_taxonomy")

# ---------------- Figure 2: convergence curves ----------------
fig, ax = plt.subplots(figsize=(7.0, 4.5))
for m, c in curves.items():
    st = STYLE[m]
    ax.plot(range(1, len(c) + 1), c, label=LABELS[m], linewidth=1.6,
            color=st["color"], linestyle=st["ls"], marker=st["marker"],
            markevery=7, markersize=5)
cen = res["centralized"]["bal"][0]
ax.axhline(cen, color="black", linestyle=(0, (1, 1)), linewidth=1.0,
           label=f"Centralized upper bound ({cen:.3f})")
ax.set_xlim(1, 60); ax.set_ylim(0.45, 1.0)
ax.set_xlabel("Communication round")
ax.set_ylabel("Global-model balanced accuracy")
ax.set_title("Figure 2. Convergence under label skew (Dirichlet α = 0.5, K = 10)")
ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
save(fig, "fig2_convergence")

# ---------------- Figure 3: accuracy vs number of clients ----------------
fig, ax = plt.subplots(figsize=(7.0, 4.5))
series = [("iid", "IID partition", dict(color="#1f4e79", ls="-", marker="o")),
          ("noniid", "Non-IID (Dirichlet α = 0.5)", dict(color="#d62728", ls="--", marker="s"))]
for key, lab, st in series:
    xs = [p["K"] for p in res["vs_clients"][key]]
    ys = [p["mean"] for p in res["vs_clients"][key]]
    es = [p["std"] for p in res["vs_clients"][key]]
    ax.errorbar(xs, ys, yerr=es, label=lab, capsize=4, linewidth=1.7,
                color=st["color"], linestyle=st["ls"], marker=st["marker"], markersize=7)
ax.axhline(res["centralized"]["bal"][0], color="black", linestyle=(0, (1, 1)),
           linewidth=1.0, label="Centralized upper bound")
ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50]); ax.set_xticklabels([5, 10, 20, 50])
ax.set_ylim(0.90, 0.99)
ax.set_xlabel("Number of federated clients (K)")
ax.set_ylabel("Final balanced accuracy (FedAvg)")
ax.set_title("Figure 3. Effect of client count at fixed total data")
ax.legend(loc="lower left", fontsize=8.5)
save(fig, "fig3_clients")

# ---------------- Figure 4: privacy-utility frontier ----------------
fig, ax = plt.subplots(figsize=(7.0, 4.5))
eps = np.array([d["epsilon"] for d in res["dp"]])
bal = np.array([d["bal_mean"] for d in res["dp"]])
err = np.array([d["bal_std"] for d in res["dp"]])
o = np.argsort(eps); eps, bal, err = eps[o], bal[o], err[o]
ax.errorbar(eps, bal, yerr=err, marker="o", markersize=7, color="#4b2e83",
            capsize=4, linewidth=1.8, label="FedAvg + central DP")
noprv = res["methods"]["fedavg"]["bal"][0]
ax.axhline(noprv, color="black", linestyle="--", linewidth=1.2,
           label=f"No DP / secure aggregation ({noprv:.3f})")
for x, y in zip(eps, bal):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Privacy budget ε (smaller = more private), δ = 10⁻⁵")
ax.set_ylabel("Balanced accuracy")
ax.set_title("Figure 4. Privacy–utility frontier (25 DP rounds, K = 10)")
ax.legend(loc="lower right", fontsize=8.5)
save(fig, "fig4_privacy_utility")
print("saved PNG+TIF at 300 dpi for figs 1-4")
