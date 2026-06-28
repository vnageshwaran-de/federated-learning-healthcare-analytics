"""Significance testing across seeds + full metrics for the DP conditions.
Reuses the functions in fl_experiment.py (importing it does not run main())."""
import json
import numpy as np
from scipy import stats
import fl_experiment as fx

Xtr, ytr, Xte, yte = fx.load_data()
d = Xtr.shape[1]
seeds = [0, 1, 2, 3, 4]
rounds, lr = 100, 0.3
K, alpha = 10, 0.5
methods = ["fedavg", "fedprox", "scaffold", "fednova", "fedadam"]

# ---- per-seed balanced accuracy for each method (no DP) ----
per_seed = {m: [] for m in methods}
for s in seeds:
    clients = fx.dirichlet_partition(ytr, K, alpha, seed=100 + s)
    for m in methods:
        r = fx.federated_run(m, clients, Xtr, ytr, Xte, yte, d, rounds, lr, seed=s)
        per_seed[m].append(r["final_bal"])

print("Per-seed balanced accuracy:")
for m in methods:
    a = np.array(per_seed[m])
    print(f"  {m:9s} mean={a.mean():.4f} sd={a.std():.4f} seeds={np.round(a,4).tolist()}")

# ---- paired tests vs FedAvg ----
base = np.array(per_seed["fedavg"])
print("\nPaired comparisons vs FedAvg (n=5 seeds):")
sig = {}
for m in methods:
    if m == "fedavg":
        continue
    x = np.array(per_seed[m])
    diff = x - base
    if np.allclose(diff, 0):
        t_p = w_p = 1.0
    else:
        t_p = stats.ttest_rel(x, base).pvalue
        try:
            w_p = stats.wilcoxon(x, base).pvalue
        except ValueError:
            w_p = float("nan")
    sig[m] = {"mean_diff": float(diff.mean()), "ttest_p": float(t_p), "wilcoxon_p": float(w_p)}
    print(f"  FedAvg vs {m:9s} mean_diff={diff.mean():+.4f}  paired-t p={t_p:.3f}  Wilcoxon p={w_p:.3f}")

# ---- DP conditions: full metrics ----
dp_rounds = 25
dp_sigmas = [12.0, 6.0, 3.0, 1.5]
print("\nCentral DP (FedAvg) full metrics:")
dp_full = []
for sgm in dp_sigmas:
    bals, aucs, worsts, reached = [], [], [], []
    for s in seeds:
        clients = fx.dirichlet_partition(ytr, K, alpha, seed=100 + s)
        r = fx.federated_run("fedavg", clients, Xtr, ytr, Xte, yte, d, dp_rounds, lr,
                             seed=s, dp_sigma=sgm, dp_clip=1.0)
        bals.append(r["final_bal"]); aucs.append(r["final_auc"]); worsts.append(r["worst_client"])
        curve = np.array(r["acc_curve"])
        hit = np.argmax(curve >= 0.95) if (curve >= 0.95).any() else -1
        reached.append(hit + 1 if hit >= 0 else None)
    eps = fx.central_dp_epsilon(sgm, dp_rounds)
    n_reached = sum(1 for x in reached if x is not None)
    dp_full.append({"sigma": sgm, "epsilon": round(eps, 2),
                    "bal": [round(np.mean(bals), 3), round(np.std(bals), 3)],
                    "auc": round(float(np.nanmean(aucs)), 3),
                    "worst": round(float(np.mean(worsts)), 3),
                    "reached_0.95_in_seeds": f"{n_reached}/5"})
    print(f"  sigma={sgm:5.1f} eps={eps:6.2f} bal={np.mean(bals):.3f}±{np.std(bals):.3f} "
          f"auc={np.nanmean(aucs):.3f} worst={np.mean(worsts):.3f} reached0.95={n_reached}/5")

json.dump({"per_seed": per_seed, "significance": sig, "dp_full": dp_full},
          open("fl_stats.json", "w"), indent=2)
print("\nsaved fl_stats.json")
