# fl-healthcare-analytics

Reproducible federated-learning experiments for privacy-preserving healthcare analytics — a comparison of aggregation strategies and a differential-privacy privacy–utility frontier on a public medical dataset.

This repository is the companion code for the book chapter *Federated Learning for Privacy-Preserving Healthcare Analytics: Architecture, Aggregation, and Deployment*. It reproduces every quantitative result, table, and figure in the chapter's evaluation section.

## What this does

Using the public **Breast Cancer Wisconsin (Diagnostic)** dataset (569 samples, 30 features, binary), the code simulates a horizontal cross-silo federation under non-IID (Dirichlet) client splits and compares:

- **Aggregation strategies:** FedAvg, FedProx, SCAFFOLD, FedNova, and FedAdam (adaptive server optimization), against **centralized** (upper bound) and **local-only** (lower bound) baselines.
- **Privacy:** secure aggregation (exact, lossless) and **central differential privacy** with an (ε, δ) budget accounted via Rényi DP composition.
- **Robustness reporting:** per-seed runs (×5) with paired t-test and Wilcoxon signed-rank significance testing.

> Note on interpretation: on this cleanly separable task the differences between aggregation rules are small and **not statistically significant** across five seeds. The experiment is intended as a reproducible *template* and a sanity check that federation recovers centralized accuracy — not as a performance ranking. Differences are expected to grow on harder, higher-dimensional tasks (e.g., a CNN on an imaging benchmark such as HAM10000 or CheXpert), to which the same protocol extends directly.

## Repository contents

| Path | Description |
|---|---|
| `fl_experiment.py` | Core simulation: data loading, Dirichlet partitioning, the five aggregation rules, DP, and the RDP accountant. Writes `fl_results.json` and `fl_curves.json`. |
| `stats_extra.py` | Significance tests across seeds and full metrics for the DP conditions. Writes `fl_stats.json`. |
| `fl_plots.py` | Generates Figures 1–4 (PNG + 300 DPI TIF) into `figures/`. |
| `fl_results.json`, `fl_curves.json`, `fl_stats.json` | Committed result artifacts from the runs reported in the chapter. |
| `figures/` | Committed figures (PNG for embedding, TIF at 300 DPI for publisher submission). |
| `requirements.txt` | Pinned dependencies. |

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

python fl_experiment.py     # -> fl_results.json, fl_curves.json   (~1-3 min, CPU only)
python stats_extra.py       # -> fl_stats.json (significance + DP metrics)
python fl_plots.py          # -> figures/fig1..fig4 (.png and .tif)
```

No GPU or specialized hardware is required. The dataset ships with scikit-learn, so no download is needed. Results are averaged over five fixed seeds and are deterministic.

## Dataset

Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Biomedical Image Processing and Biomedical Visualization, 1905*, 861–870. https://doi.org/10.1117/12.148698 — distributed with scikit-learn as `sklearn.datasets.load_breast_cancer`.

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this code, please cite the chapter (see [CITATION.cff](CITATION.cff)). A note will be added here with the final publication and (if archived) the Zenodo DOI.
