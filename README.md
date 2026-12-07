# Quasi-Oracle Arrays

Supplementary pure-Python code and experimental data for **"Quasi-Oracle Arrays"** (Annie Yao, Department of Statistics and Actuarial Science, Simon Fraser University).

An interactive browser for all 70 constructed design matrices, their full Hamming distance distributions, optimality certificates, and downloadable CSVs is available at [anniey.com/projects/quasi-oracle-arrays](https://anniey.com/projects/quasi-oracle-arrays/).

## Repository contents

| Path | Description |
| --- | --- |
| `design_matrix.py` | Balanced $U(n, s^m)$ design class, Hamming distance distribution, sequential maximin comparison, modified Morris–Mitchell criterion $\phi_q^H$, greedy construction (Algorithm 1), and local neighbourhood search. |
| `search.py` | Deterministic pure-Python baseline pipeline across all 70 settings ($s \in \{2,\dots,7\}$, $\beta \in \{2,\dots,8\}$, $m \in \{m_l, m_u\}$): best of 1,000 greedy candidates → local search. |
| `annealing.py` | Pure-Python simulated annealing kernel (step-1 within-column swaps preserving balance, $q = 20$, log-sum Morris–Mitchell cost $C(\mathbf{D}) = 10 \ln \sum_{k=1}^m f_k k^{-20}$) with incremental Hamming updates, exact sequentially maximin incumbent tracking, and Lemma 1 / Proposition 4 early stopping. |
| `sa_sweep.py` | Single full-factorial simulated annealing hyperparameter sweep across all 60 distinct-row settings ($n \le s^m$): $T_0 \in \{0.25, 0.5, 1.0\} \times \alpha \in \{0.985, 0.990, 0.993\} \times L \in \{1{,}000m, 2{,}000m, 4{,}000m\} \times \text{start} \in \{\text{local}, \text{random}\} \times 3$ paired seeds (54 configurations, 9,720 runs), resumable via SQLite checkpointing. |
| `experiments.py` | CLI for the greedy-vs-random comparison (Tables 1–2), $\phi_q^H$ Spearman rank correlation study (Figure 1), baseline pipeline execution, and dataset verification. |
| `verify_study.py` | Zero-dependency verification script checking source hashes, matrix balance, Hamming distance distributions, all SQLite SA sweep trials, and Lemma 1 / Proposition 4 optimality counts. |
| `data/` | Saved baseline search results (`results.json`), best designs across all 70 settings (`best_designs.json`), greedy-vs-random table data (`greedy_vs_random.csv`), and $q$-selection data (`q_selection.csv`). |
| `sa_sweep/` | Saved hyperparameter sweep protocol (`protocol.json`), raw trial records (`trials.sqlite`), and aggregated configuration rankings, main effects, and best matrices (`results.json`). |

## Quick verification

Verify all saved matrices, SQLite trial records, and paper counts using only the Python standard library (Python 3.10+):

```sh
python3 verify_study.py
```

Expected optimality progression across the 70 parameter settings (matching the paper):

- **Greedy (best of 1,000)**: 20 / 70 optimal (8 oracle arrays, 12 Proposition 4)
- **Local search**: 24 / 70 optimal (9 oracle arrays, 15 Proposition 4)
- **Simulated annealing sweep**: 35 / 70 optimal (10 oracle arrays, 2 non-oracle ideals $U(20,5^7)$ and $U(18,6^9)$ via Lemma 1, 23 Proposition 4)

Recommended default configuration from the 54-configuration sweep: $T_0 = 0.25$ (or $0.50$), $\alpha = 0.993$ (600 temperature levels), $L = 4{,}000m$ proposals per level, starting from local search (mean runtime ~14 s per setting in pure Python, zero regressions against local search); pair with fresh distinct-row random starts when multiple restarts are affordable.

## Reproducing the experiments

Requires Python 3.10+ and NumPy (`requirements.txt`):

```sh
python3 -m pip install -r requirements.txt

# Verify baseline pipeline handoffs and source fingerprints
python3 experiments.py verify

# Print baseline stage summaries as CSV
python3 experiments.py summarize

# Reproduce Tables 1–2 (5,000 greedy vs. random pairs per setting)
python3 experiments.py compare --trials 5000

# Reproduce Figure 1 (Spearman rank correlation for q = 1..20)
python3 experiments.py rank --seed 1 --samples 1000 --q-max 20

# Re-run the baseline pipeline (greedy → local search)
python3 experiments.py run

# Run the full 54-config × 3-seed simulated annealing hyperparameter sweep
python3 sa_sweep.py --workers 7
```
