"""
Federated learning simulation on the Breast Cancer Wisconsin (Diagnostic) dataset.
A genuine experiment: logistic-regression model trained under FedAvg, FedProx,
SCAFFOLD, FedNova, FedAdam, plus centralized and local-only baselines, and central
differential privacy at computed (epsilon, delta). Non-IID partitioning via a
Dirichlet split. Results are averaged over multiple seeds. No values are invented.
"""
import json
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

RNG_DATA = 12345
DELTA = 1e-5

# ----------------------------- data ---------------------------------------
def load_data(seed=RNG_DATA):
    d = load_breast_cancer()
    X, y = d.data, d.target  # 569 x 30, binary (malignant=0, benign=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          stratify=y, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), ytr.astype(float), sc.transform(Xte), yte.astype(float)

def dirichlet_partition(y, K, alpha, seed):
    """Label-skewed partition: per class, draw client proportions ~ Dir(alpha)."""
    rng = np.random.default_rng(seed)
    idx_by_class = [np.where(y == c)[0] for c in np.unique(y)]
    client_idx = [[] for _ in range(K)]
    for idx in idx_by_class:
        rng.shuffle(idx)
        props = rng.dirichlet(alpha * np.ones(K))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx, cuts)):
            client_idx[k].extend(part.tolist())
    return [np.array(c, dtype=int) for c in client_idx if len(c) > 0]

def iid_partition(y, K, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return [c for c in np.array_split(idx, K) if len(c) > 0]

# ----------------------------- model --------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def predict_proba(w, b, X):
    return sigmoid(X @ w + b)

def grad(w, b, X, y, l2=1e-4):
    p = predict_proba(w, b, X)
    err = p - y
    gw = X.T @ err / len(y) + l2 * w
    gb = np.mean(err)
    return gw, gb

def local_train(w0, b0, X, y, epochs, lr, prox_mu=0.0, correction=None):
    """Full-batch gradient descent for `epochs` steps. Returns params + #steps."""
    w, b = w0.copy(), float(b0)
    cw, cb = (correction if correction is not None else (np.zeros_like(w), 0.0))
    steps = 0
    for _ in range(epochs):
        gw, gb = grad(w, b, X, y)
        if prox_mu > 0:
            gw = gw + prox_mu * (w - w0)
            gb = gb + prox_mu * (b - b0)
        # SCAFFOLD correction term (c - c_i)
        gw = gw + cw
        gb = gb + cb
        w -= lr * gw
        b -= lr * gb
        steps += 1
    return w, b, steps

def evaluate(w, b, Xte, yte):
    p = predict_proba(w, b, Xte)
    yhat = (p >= 0.5).astype(float)
    bal = balanced_accuracy_score(yte, yhat)
    try:
        auc = roc_auc_score(yte, p)
    except ValueError:
        auc = float("nan")
    return bal, auc

# ----------------------- federated training loops -------------------------
def make_local_epochs(K, rng, heterogeneous):
    if heterogeneous:
        return rng.integers(1, 6, size=K)  # system heterogeneity: 1..5 local epochs
    return np.full(K, 3)

def federated_run(method, clients, Xtr, ytr, Xte, yte, d, rounds, lr,
                  seed, target=0.95, prox_mu=0.1, dp_sigma=None, dp_clip=1.0):
    rng = np.random.default_rng(seed)
    w = np.zeros(d); b = 0.0
    K = len(clients)
    n_k = np.array([len(c) for c in clients], dtype=float)
    local_epochs = make_local_epochs(K, rng, heterogeneous=(method in ("fednova",)) or True)
    # SCAFFOLD state
    c_server_w = np.zeros(d); c_server_b = 0.0
    c_client_w = [np.zeros(d) for _ in range(K)]
    c_client_b = [0.0 for _ in range(K)]
    # FedAdam server state
    m_w = np.zeros(d); v_w = np.zeros(d); m_b = 0.0; v_b = 0.0
    acc_curve = []
    rounds_to_target = None
    comm_units = 0  # count of model-sized payloads exchanged (down+up)

    for t in range(rounds):
        dw_list, db_list, tau_list = [], [], []
        for k, idx in enumerate(clients):
            Xk, yk = Xtr[idx], ytr[idx]
            E = int(local_epochs[k])
            corr = None
            if method == "scaffold":
                corr = (c_server_w - c_client_w[k], c_server_b - c_client_b[k])
            wk, bk, steps = local_train(w, b, Xk, yk, E, lr,
                                        prox_mu=(prox_mu if method == "fedprox" else 0.0),
                                        correction=corr)
            dw = wk - w; db = bk - b
            if method == "scaffold":
                new_cw = c_client_w[k] - c_server_w + (w - wk) / (steps * lr)
                new_cb = c_client_b[k] - c_server_b + (b - bk) / (steps * lr)
                c_client_w[k], c_client_b[k] = new_cw, new_cb
            dw_list.append(dw); db_list.append(db); tau_list.append(steps)
            comm_units += 2
        n_total = n_k.sum()
        wts = n_k / n_total
        DW = np.array(dw_list); DB = np.array(db_list); TAU = np.array(tau_list, dtype=float)

        if method == "fednova":
            # normalize each client update by its number of steps, then weight & rescale
            eff_tau = np.sum(wts * TAU)
            norm_dw = (DW / TAU[:, None]); norm_db = (DB / TAU)
            agg_dw = eff_tau * np.sum(wts[:, None] * norm_dw, axis=0)
            agg_db = eff_tau * np.sum(wts * norm_db)
        else:
            agg_dw = np.sum(wts[:, None] * DW, axis=0)
            agg_db = np.sum(wts * DB)

        # central differential privacy on the aggregate (clip per-client, add Gaussian noise)
        if dp_sigma is not None:
            clipped = []
            for dw, db in zip(dw_list, db_list):
                vec = np.concatenate([dw, [db]])
                norm = np.linalg.norm(vec)
                vec = vec * min(1.0, dp_clip / (norm + 1e-12))
                clipped.append(vec)
            # DP-FedAvg: average clipped updates; noise scaled to clipping bound.
            S = np.sum(clipped, axis=0)
            noise = rng.normal(0, dp_sigma * dp_clip, size=S.shape)
            S = (S + noise) / K
            agg_dw = S[:-1]; agg_db = S[-1]

        if method == "fedadam":
            g_w = -agg_dw; g_b = -agg_db  # pseudo-gradient
            beta1, beta2, eta, eps = 0.9, 0.99, 0.05, 1e-3
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w ** 2
            m_b = beta1 * m_b + (1 - beta1) * g_b
            v_b = beta2 * v_b + (1 - beta2) * g_b ** 2
            w = w - eta * m_w / (np.sqrt(v_w) + eps)
            b = b - eta * m_b / (np.sqrt(v_b) + eps)
        else:
            w = w + agg_dw; b = b + agg_db

        if method == "scaffold":
            c_server_w = np.mean(c_client_w, axis=0)
            c_server_b = float(np.mean(c_client_b))

        bal, auc = evaluate(w, b, Xte, yte)
        acc_curve.append(bal)
        if rounds_to_target is None and bal >= target:
            rounds_to_target = t + 1

    # per-client (worst) accuracy of the final global model
    client_accs = []
    for idx in clients:
        # evaluate global model on a held-out portion is not available per client;
        # report training-distribution accuracy proxy: accuracy on that client's data
        Xk, yk = Xtr[idx], ytr[idx]
        if len(np.unique(yk)) > 0:
            yhat = (predict_proba(w, b, Xk) >= 0.5).astype(float)
            client_accs.append(balanced_accuracy_score(yk, yhat) if len(np.unique(yk)) > 1
                               else float((yhat == yk).mean()))
    worst = float(np.min(client_accs)) if client_accs else float("nan")
    final_bal, final_auc = evaluate(w, b, Xte, yte)
    return {
        "final_bal": final_bal, "final_auc": final_auc, "worst_client": worst,
        "rounds_to_target": rounds_to_target if rounds_to_target else rounds,
        "comm_units": comm_units, "acc_curve": acc_curve,
    }

def centralized_run(Xtr, ytr, Xte, yte, d, rounds=300, lr=0.3):
    w = np.zeros(d); b = 0.0
    for _ in range(rounds):
        gw, gb = grad(w, b, Xtr, ytr)
        w -= lr * gw; b -= lr * gb
    bal, auc = evaluate(w, b, Xte, yte)
    return {"final_bal": bal, "final_auc": auc}

def local_only_run(clients, Xtr, ytr, Xte, yte, d, epochs=150, lr=0.3):
    accs, aucs = [], []
    for idx in clients:
        w = np.zeros(d); b = 0.0
        Xk, yk = Xtr[idx], ytr[idx]
        if len(np.unique(yk)) < 2:
            continue
        for _ in range(epochs):
            gw, gb = grad(w, b, Xk, yk); w -= lr * gw; b -= lr * gb
        bal, auc = evaluate(w, b, Xte, yte)
        accs.append(bal); aucs.append(auc)
    return {"final_bal": float(np.mean(accs)), "final_auc": float(np.nanmean(aucs)),
            "worst_client": float(np.min(accs))}

# --------------------------- DP accountant --------------------------------
def central_dp_epsilon(sigma, rounds, delta=DELTA):
    """RDP accounting for T compositions of the Gaussian mechanism (full participation).
    Noise multiplier z = sigma (noise std / L2 sensitivity). Returns epsilon."""
    alphas = np.concatenate([np.arange(2, 64), np.array([128, 256])])
    best = np.inf
    for a in alphas:
        rdp = rounds * a / (2.0 * sigma ** 2)        # RDP of Gaussian mech, composed
        eps = rdp + np.log(1.0 / delta) / (a - 1.0)  # RDP -> (eps, delta)
        best = min(best, eps)
    return float(best)

# ------------------------------- main -------------------------------------
def main():
    Xtr, ytr, Xte, yte = load_data()
    d = Xtr.shape[1]
    seeds = [0, 1, 2, 3, 4]
    rounds, lr = 100, 0.3
    methods = ["fedavg", "fedprox", "scaffold", "fednova", "fedadam"]

    # ---- Table 3 / Figure 2 : K=10, Dirichlet alpha=0.5 ----
    K, alpha = 10, 0.5
    main_results = {m: {"bal": [], "auc": [], "worst": [], "rounds": [], "comm": []}
                    for m in methods}
    curves = {m: [] for m in methods}
    for s in seeds:
        clients = dirichlet_partition(ytr, K, alpha, seed=100 + s)
        for m in methods:
            r = federated_run(m, clients, Xtr, ytr, Xte, yte, d, rounds, lr, seed=s)
            main_results[m]["bal"].append(r["final_bal"])
            main_results[m]["auc"].append(r["final_auc"])
            main_results[m]["worst"].append(r["worst_client"])
            main_results[m]["rounds"].append(r["rounds_to_target"])
            main_results[m]["comm"].append(r["comm_units"])
            curves[m].append(r["acc_curve"])

    cen = [centralized_run(Xtr, ytr, Xte, yte, d) for _ in seeds]
    loc = []
    for s in seeds:
        clients = dirichlet_partition(ytr, K, alpha, seed=100 + s)
        loc.append(local_only_run(clients, Xtr, ytr, Xte, yte, d))

    # ---- DP conditions (FedAvg + central DP), Figure 4 ----
    # Model converges within ~8 rounds, so DP runs use fewer rounds, which keeps the
    # composed privacy budget meaningful under full-participation (no amplification).
    dp_rounds = 25
    dp_sigmas = [12.0, 6.0, 3.0, 1.5]  # higher sigma = more privacy = smaller epsilon
    dp_results = []
    for sig in dp_sigmas:
        bals = []
        for s in seeds:
            clients = dirichlet_partition(ytr, K, alpha, seed=100 + s)
            r = federated_run("fedavg", clients, Xtr, ytr, Xte, yte, d, dp_rounds, lr,
                              seed=s, dp_sigma=sig, dp_clip=1.0)
            bals.append(r["final_bal"])
        eps = central_dp_epsilon(sig, dp_rounds)
        dp_results.append({"sigma": sig, "epsilon": eps, "dp_rounds": dp_rounds,
                           "bal_mean": float(np.mean(bals)), "bal_std": float(np.std(bals))})

    # ---- Figure 3 : accuracy vs number of clients ----
    Ks = [5, 10, 20, 50]
    vs_clients = {"iid": [], "noniid": []}
    for K_ in Ks:
        for regime in ("iid", "noniid"):
            bals = []
            for s in seeds:
                if regime == "iid":
                    clients = iid_partition(ytr, K_, seed=100 + s)
                else:
                    clients = dirichlet_partition(ytr, K_, 0.5, seed=100 + s)
                r = federated_run("fedavg", clients, Xtr, ytr, Xte, yte, d, rounds, lr, seed=s)
                bals.append(r["final_bal"])
            vs_clients[regime].append({"K": K_, "mean": float(np.mean(bals)),
                                       "std": float(np.std(bals))})

    def ms(x):
        return [float(np.mean(x)), float(np.std(x))]

    out = {
        "dataset": "Breast Cancer Wisconsin (Diagnostic); 569 samples, 30 features, binary",
        "setup": {"clients_K": K, "dirichlet_alpha": alpha, "rounds": rounds,
                  "lr": lr, "model": "logistic regression", "seeds": seeds,
                  "local_epochs": "heterogeneous, 1-5 per client", "delta": DELTA,
                  "target_for_rounds": 0.95},
        "centralized": {"bal": ms([c["final_bal"] for c in cen]),
                        "auc": ms([c["final_auc"] for c in cen])},
        "local_only": {"bal": ms([c["final_bal"] for c in loc]),
                       "auc": ms([c["final_auc"] for c in loc]),
                       "worst": ms([c["worst_client"] for c in loc])},
        "methods": {m: {"bal": ms(main_results[m]["bal"]),
                        "auc": ms(main_results[m]["auc"]),
                        "worst": ms(main_results[m]["worst"]),
                        "rounds": ms(main_results[m]["rounds"]),
                        "comm": ms(main_results[m]["comm"])}
                    for m in methods},
        "dp": dp_results,
        "vs_clients": vs_clients,
    }
    with open("fl_results.json", "w") as f:
        json.dump(out, f, indent=2)
    # save curves (mean over seeds) for figure 2
    curve_means = {m: np.mean(np.array(curves[m]), axis=0).tolist() for m in methods}
    with open("fl_curves.json", "w") as f:
        json.dump(curve_means, f)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
