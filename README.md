# Bolt Experiments

Experiment and analysis scripts reproducing the results of our [paper](https://arxiv.org/abs/2605.17000) (ICLR 2027) on [`bolt`](https://github.com/chewwt/bolt), a benchmark suite for Bayesian optimization of expensive LLM tasks.

Every runner writes a JSON file in a shared output format, so results are directly comparable across methods and can be plotted by the same `bolt_exp.plot_results`.

Related repos:

- [`bolt`](https://github.com/chewwt/bolt) — the benchmark suite (surrogate-backed problems)
- [`bolt-data`](https://github.com/chewwt/bolt-data) — data collection and surrogate training

---

## Install

Requires Python >= 3.10.

```bash
pip install -r requirements.txt
```

`bolt-bench` pulls its surrogates from the HuggingFace Hub on first use; no local data is needed to run the optimizers.

`bolt_exp.figures.plot_emulators` plots surrogate diagnostics against raw eval data from the surrogates' collection runs. That data (held-out val sets plus the DM Pareto front and noise targets) is committed under `data/`, along with the cached MLHGP noise-learning sweep, so the figure scripts run without extra setup. The PCO figures read their candidate tables through the `bolt` problems instead, which download them from the Hub on first use. Override the defaults with the `--*_path` flags to point at your own collection runs.

---

## Layout

Everything is invoked as a module from the **repository root**:
`python -m bolt_exp.<subpackage>.<module>`.

```
bolt_exp/
├── plot_results.py        plotting library + CLI, shared by the figure scripts
├── hpo_flops.py           the training-FLOPs formula and its derivation
├── mlhgp.py               Most Likely Heteroscedastic GP (Kersting et al., 2007)
├── constrained_acqf.py    constrained acquisitions for PCO (UCB-C, CMES-IBO, cKG, ADMMBO)
├── parallel_prior.py      physics-informed GP prior means for PCO (--prior_mean)
├── emulator_functions.py  non-MLP surrogate wrappers (GP, KRR, GBT, scaling/mixing laws, ridge)
├── emulator_version.py    records which emulator version a run used
├── local_emulator.py      redirect HF Hub emulators/datasets to local dirs (BOLT_LOCAL_EMULATORS)
├── runners/               BO runners; each writes a result JSON
├── analysis/              analyses, LaTeX / Markdown tables
└── figures/               paper figures
scripts/                   shell drivers for the full sweeps and figure sets
plot_configs/              per-figure plot styling (colors, labels, ordering)
results/                   experiment output JSONs (files > 5 MiB ship gzipped; runners write here)
tables/                    generated LaTeX / Markdown tables used in the paper
data/                      raw eval data behind the surrogates, MLHGP cache
```

Rendered paper figures (`pics/`) are not committed; regenerate them on demand with `bash scripts/plot_figs.sh` (see [Plotting and analysis](#plotting-and-analysis)).

### Results

All merged result files behind the paper's figures and tables are committed under `results/`. Files > 5 MiB are gzipped (`*.json.gz`), and all are read via `bolt_exp.load_result`.

`hpo_fd_*` runs carry a `cost{c}` tag selected from the 50-iteration cost-scale sweep (`results/ablations/cost_sensitivity/`, 6 acquisitions × 3 scales per problem): lowest final normalised regret on `hpo_fd_step` / `hpo_fd_model`, and lowest final log simple regret on `hpo_fd_2d` (disjoint seeds 10–19 via `scripts/run_cost_scales.sh`). The UCB β sweeps (0.5–30) sit beside the main results in `results/hpo/` and `results/dm/`. Real-LLM runs live under `results/real/`, and sensitivity/emulator ablations under `results/ablations/{cost_sensitivity,noise_sensitivity,emu_families}/`.

To regenerate the emulator benchmark runs, use `scripts/run_*.sh` and `scripts/sweep_*_noise.sh`, then `bash scripts/plot_figs.sh`. (Real-LLM runs in `results/real/`, non-MLP emulator sweeps in `results/ablations/emu_families/`, and the MLHGP cache in `data/` are precomputed.) The BoTorch runners (`test_w_botorch_{mixed,mf2d,dm,po,pco}`) can also be sharded one seed per process (`--trials 1 --seed_offset <s>`) and joined with `python -m bolt_exp.analysis.merge_seed_runs <dir>`.

---

## Problems

### HPO

| Problem | Fidelity | Dims | Cost model | Description |
|---|---|---|---|---|
| `hpo` | None (single-fidelity) | 7 | `1.0` | `Qwen3-8B-Base` LoRA fine-tuning HPO at full training budget |
| `hpo_fd_step` | Continuous ∈ [0, 1] | 8 | `0.05 + 0.95 × s` | Same task; fidelity `s` = normalised training token count (1e5–9.1e6 tokens) |
| `hpo_fd_model` | Discrete ∈ {0, 1} | 8 | `0.53` (4B) / `1.0` (8B) | Same task; fidelity `m` = model size (`0` = `Qwen3-4B-Base`, `1` = `Qwen3-8B-Base`) |
| `hpo_fd_2d` | 2-D mixed `(m, s)` | 9 | `λ(m) × λ(s)` ∈ `[0.0265, 1.0]` | Joint discrete model size (`4B` / `8B`) × continuous training tokens (`[0, 1]`); target `(8B, 1.0)` |

All HPO and DM problems are noisy by default at the repeat-run noise level measured on the real task (`--noise_std` overrides it), except `dm_curriculum_heteroscedastic`, which uses the learned noise emulator and ignores `--noise_std`.

### Data Mixture (DM)

| Problem | Type | Dims | Description |
|---|---|---|---|
| `dm_curriculum` | Single-objective | 6 | Data mixture selection; two 3-simplex groups; maximise a scalar LLM metric |
| `dm_curriculum_mo` | Multi-objective | 6 | Same; three objectives evaluated jointly |
| `dm_curriculum_heteroscedastic` | Single-objective, heteroscedastic | 6 | Same with input-dependent observation noise from a learned noise emulator |

### Prompt Optimization (PO)

| Problem | Type | Dims | Description |
|---|---|---|---|
| `po128` / `po256` / `po512` / `po768` | Discrete candidate set | 128–768 | Nearest-neighbour lookup over 5014 tabular prompt embeddings, scored by MATH500 0-shot accuracy on Qwen3-14B |

### Parallelism Configuration Optimization (PCO)

| Problem | Type | Dims | Description |
|---|---|---|---|
| `pco16` | Black-box constraint, discrete candidate set | 8 | Parallelism configuration of distributed LLM training on 16 GPUs; 919 configurations, 632 feasible |
| `pco32` | Black-box constraint, discrete candidate set | 8 | 40-layer model on 32 GPUs; 379 configurations, 339 feasible |
| `pco64` | Black-box constraint, discrete candidate set | 8 | 64-layer model on 64 GPUs; 780 configurations, 560 feasible |

Maximise training throughput subject to a *hidden* constraint: an infeasible configuration runs out of GPU memory, so its throughput is never measured. The problem imputes those rows from their nearest feasible neighbours, so the objective model is fit on every observation; the constraint model is fit on the memory margin, in BoTorch's sign convention (feasible where `c(x) <= 0`). The search space is the finite table of valid configurations — the parallelism degrees must multiply to the GPU count — so acquisitions are maximised over `prob.candidates()`, not over the bounding box. The tables are small, which is why the budgets are 100 iterations (50 on `pco32`).

---

## Methods by Problem

| Problem(s) | Runner | Methods / Flags |
|---|---|---|
| `hpo` | `bolt_exp.runners.test_w_botorch_mixed`<br>`bolt_exp.runners.test_w_baselines_hpo` | `--acq_fn ei/qnei/ucb/mes/gibbon/pes/jes/ts`<br>`--method random/tpe/cmaes` |
| `hpo_fd_step`, `hpo_fd_model` | `bolt_exp.runners.test_w_botorch_mixed`<br>`bolt_exp.runners.test_w_baselines_hpo` | `--acq_fn ei/qnei/ucb/pes/mfmes/mfgibbon` (`--cost_scale`)<br>`--method random/bohb` (`hpo_fd_step`), `random/asha` (`hpo_fd_model`) |
| `hpo_fd_2d` | `bolt_exp.runners.test_w_botorch_mf2d` | `--acq_fn ei/qnei/ucb/pes/mfmes/mfgibbon` (`--cost_scale`), `--method random/bohb` |
| `dm_curriculum` | `bolt_exp.runners.test_w_botorch_dm` | `--acq_fn ei/qnei/ucb/kg/mes/gibbon/pes/jes/ts/random` |
| `dm_curriculum_mo` | `bolt_exp.runners.test_w_botorch_dm`<br>`bolt_exp.runners.test_w_baselines_mo` | `--acq_fn qnehvi/qparego/jes_mo/mes_mo/pes_mo/random`<br>`--method tsemo/nsga2` |
| `dm_curriculum_heteroscedastic` | `bolt_exp.runners.test_w_botorch_dm` | Same SO acquisitions with `--known_noise` or `--mlhgp` (Kersting et al., 2007) |
| `po128` – `po768` | `bolt_exp.runners.test_w_botorch_po` | `--acq_fn ei/qnei/ucb/mes/gibbon/pes/jes/ts/random`, optional `--turbo` or `--baxus` |
| `pco16`, `pco32`, `pco64` | `bolt_exp.runners.test_w_botorch_pco` | `--acq_fn ei/qnei/ucb_c/cts/scbo/cmes_ibo/ckg/admmbo/tpe/cmaes/random`, optional `--prior_mean`, `--ls_floor`, `--no_repeats` |

For PCO, `--prior_mean` swaps the constant GP mean for an analytic distributed-training prior (`bolt_exp/parallel_prior.py`, tagged `_prior`), and `--no_repeats` removes already-evaluated configs from the pool. Implementation notes for each constrained-BO method are in the header of `bolt_exp/runners/test_w_botorch_pco.py`.

---

## Usage Examples

```bash
# DM — single-objective
python -m bolt_exp.runners.test_w_botorch_dm --problem dm_curriculum --acq_fn ei --iterations 100 --trials 3

# DM — multi-objective
python -m bolt_exp.runners.test_w_botorch_dm --problem dm_curriculum_mo --acq_fn qnehvi --iterations 100 --trials 3

# HPO — GP-BO (BoTorch)
python -m bolt_exp.runners.test_w_botorch_mixed --problem hpo --acq_fn ucb --iterations 100 --trials 3
python -m bolt_exp.runners.test_w_botorch_mixed --problem hpo_fd_step --acq_fn ucb --cost_scale 0.05 --iterations 100 --trials 3
python -m bolt_exp.runners.test_w_botorch_mixed --problem hpo_fd_model --acq_fn ucb --cost_scale 0.01 --iterations 100 --trials 3
python -m bolt_exp.runners.test_w_botorch_mf2d --acq_fn ei --cost_scale 0.005 --iterations 200 --initial_random_samples 10 --trials 3 --results_folder hpo_fd_2d

# HPO — baselines
python -m bolt_exp.runners.test_w_baselines_hpo --problem hpo --method tpe --iterations 100 --trials 3
python -m bolt_exp.runners.test_w_baselines_hpo --problem hpo_fd_step --method bohb --iterations 100 --trials 3
python -m bolt_exp.runners.test_w_baselines_hpo --problem hpo_fd_model --method asha --iterations 100 --trials 3
python -m bolt_exp.runners.test_w_botorch_mf2d --method bohb --iterations 200 --initial_random_samples 10 --trials 3 --results_folder hpo_fd_2d

# PO
python -m bolt_exp.runners.test_w_botorch_po --problem po128 --acq_fn qnei --noise_std 0.001 --iterations 100 --trials 3
python -m bolt_exp.runners.test_w_botorch_po --problem po768 --acq_fn qnei --turbo --noise_std 0.001 --iterations 100 --trials 3

# PCO
python -m bolt_exp.runners.test_w_botorch_pco --problem pco32 --acq_fn ucb_c --noise_std 0.001 --iterations 50 --trials 3
python -m bolt_exp.runners.test_w_botorch_pco --problem pco64 --acq_fn qnei --prior_mean --noise_std 0.001 --iterations 100 --trials 3

# Full sweeps (as used in the paper)
bash scripts/run_botorch_dm.sh
bash scripts/run_botorch_mixed.sh
bash scripts/run_cost_scales.sh
bash scripts/run_ucb_betas.sh
bash scripts/run_baselines.sh
bash scripts/run_botorch_po.sh
bash scripts/run_botorch_pco.sh

# Noise-sensitivity sweeps (PCO and PO, --gpus requires Bash >= 5.1)
bash scripts/sweep_pco_noise.sh
bash scripts/sweep_po_noise.sh --problem po128 --std 0.01 --gpus 0,1,2,3
bash scripts/sweep_po_noise.sh --problem po256 --std 0.01 --gpus 0,1,2,3
bash scripts/sweep_po_noise.sh --problem po128 --std 0.02 --gpus 0,1,2,3
python -m bolt_exp.analysis.merge_seed_runs results/ablations/noise_sensitivity/po_init10_std0.01
python -m bolt_exp.analysis.merge_seed_runs results/ablations/noise_sensitivity/po_init10_std0.02
```

The single commands above are short runs, while `scripts/run_*.sh` hold the paper's settings (10 trials, or 5 for PO, and 200 iterations, or 100 / 50 for PCO). PO and PCO are noiseless unless `--noise_std` is passed (the paper uses `0.001`). On multi-fidelity HPO problems, `--iterations 200` is a full-fidelity cost budget (`prob.cost`). `--cost_scale` scales only the acquisition cost penalty (default 0.01, paper uses 0.005–0.05 in `scripts/run_botorch_mixed.sh`).

Results are saved under `results/{hpo,hpo_fd_2d,dm,po,pco16,pco32,pco64}/` (with real-LLM runs under `results/real/` and ablations under `results/ablations/`).

---

## Plotting and analysis

Paper figures are omitted from the repository (`pics/` is gitignored) and regenerated directly from `results/`, `data/`, and `plot_configs/` via `scripts/plot_figs.sh`:

```bash
# Regenerate all default paper figure families into pics/<family>/
bash scripts/plot_figs.sh

# Regenerate specific families or optional appendix/ablation targets
# Default families: hpo, hpo_mf, dm (includes dm_het_noise), po, pco (includes pco_tracks), emulator, mlhgp
# Optional targets: hpo_mf_2d, emu_families, noise_sensitivity
bash scripts/plot_figs.sh pco,dm_batch
bash scripts/plot_figs.sh hpo_mf_2d,emu_families,noise_sensitivity

# Regenerate paper tables
python -m bolt_exp.analysis.collate_po_regret && python -m bolt_exp.analysis.po_latex_table
python -m bolt_exp.analysis.table_wall_clock
python -m bolt_exp.analysis.table_noise_rank_sensitivity
python -m bolt_exp.analysis.table_real_vs_emulated_fit
python -m bolt_exp.analysis.analyse_emulator_families

# A single figure (standard single-objective DM runs only — avoid globbing MO / heteroscedastic / batch runs together)
python -m bolt_exp.plot_results \
    results/dm/dm_curriculum_{ei,gibbon,jes,kg,mes,pes,qnei,random,ts,ucb,ucb_beta2.0}_10trials_200iterations_results.json* \
    --out dm_simple.pdf --metric log_simple_regret_all \
    --bo-iter --config plot_configs/dm_okabe_ito.yaml --mean-rank
```

Headline metrics: `log_simple_regret_all` for single-objective problems, `log_best_hv_diff_true_all` for multi-objective. `--mean-rank` (or `--rank` in `scripts/plot_figs.sh`) also writes a `*_rank` figure of each method's mean rank over time; `--flops` puts the HPO runs on a training-FLOPs x axis.

| Script | Purpose |
|---|---|
| `bolt_exp.plot_results` | Main regret / hypervolume curves, mean-rank plots, FLOPs axis |
| `bolt_exp.figures.plot_emulators` | Surrogate diagnostics (landscape, predicted-vs-actual, Pareto front) |
| `bolt_exp.figures.plot_fidelity_proportions` | Fidelity usage over the 1-D and 2-D multi-fidelity HPO runs |
| `bolt_exp.figures.plot_cost_scale_grid` | HPO multi-fidelity cost-scale sensitivity grids |
| `bolt_exp.figures.plot_pco_plateau`, `bolt_exp.figures.plot_pco_outcomes` | PCO throughput landscape; final outcomes (pass `--all-views` for success rates and rank heatmaps) |
| `bolt_exp.figures.plot_real_vs_emulated`, `bolt_exp.figures.plot_spearman_grid`, `bolt_exp.analysis.table_real_vs_emulated_fit` | Emulator validation: BO on the real tasks vs on the emulators, and emulator fit on the points the real runs visited (`tables/real_vs_emulated_fit.md`) |
| `bolt_exp.analysis.analyse_emulator_families` | Emulator model-family ablation: method-ranking agreement across surrogate classes (`tables/emu_families_overview.tex`); precomputed outputs are committed under `results/ablations/emu_families/analysis/`. Re-running the non-MLP `*_emu_*` sweeps requires locally staged emulators under `models/staged/`, exported via `bolt-data`'s `bolt_data/ablation/export_emulator.py`. |
| `bolt_exp.analysis.table_noise_rank_sensitivity` | Spearman rank correlation of PCO and PO method rankings across observation noise levels (`tables/noise_rank_sensitivity.md`) |
| `bolt_exp.analysis.mlhgp_noise_vs_bo_iter`, `bolt_exp.figures.plot_mlhgp_noise_learning` | How well MLHGP's learned noise tracks the true noise as BO collects data |
| `bolt_exp.analysis.merge_seed_runs` | Join per-seed result shards into one multi-trial file |
| `bolt_exp.hpo_flops`, `bolt_exp.analysis.compute_hpo_flops` | Training-FLOPs model behind `plot_results --flops`; `compute_hpo_flops` prints the FLOPs figures' x-axis limit |
| `bolt_exp.analysis.collate_po_regret`, `bolt_exp.analysis.po_latex_table`, `bolt_exp.analysis.table_wall_clock` | `collate_po_regret` writes `results/po_final_regret.csv`, which `po_latex_table` turns into `tables/po_delta_table.tex`; `table_wall_clock` writes the wall-clock tables (`tables/wall_clock_{hpo_dmo,po,pco}.tex`) |
| `bolt_exp.analysis.find_optimal` | Re-derive a problem's `_optimal_value` / `_optimizers` (pass `--free_fidelity` for `hpo_fd_step` / `hpo_fd_2d`) |
| `bolt_exp.analysis.analyse_po_pca` | PO embedding PCA analysis reported in the appendix |

---

## Result JSON format

Each file stores run metadata and a `trials` list with evaluated inputs/outputs and regret or hypervolume curves (`log_simple_regret_all`, `log_best_hv_diff_true_all`). Refer to the committed JSONs under [`results/`](results/) for the exact fields per problem.
