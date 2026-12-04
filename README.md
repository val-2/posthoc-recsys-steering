# Post-hoc Steering of Embeddings in Recommender Systems: Long-Tail Exposure and Calibration

Code of the master's thesis by Valerio Di Maggio, Politecnico di Bari, academic year 2025-2026.

The thesis moves the user and item embeddings of trained recommenders at inference time, without retraining, to raise the exposure of long-tail items and to bring the popularity mix of each list closer to the user's history. The code trains the backbones (MF and LightGCN with a BPR or a softmax loss), applies the post-hoc steering methods, compares them with re-ranking baselines (MMR, xQuAD) and with PopDCL, which corrects popularity during training, and evaluates every list with WarpRec.

The final analyses use four datasets (MovieLens 100K, MovieLens 1M, Amazon Video Games 2014 5-core, LastFM), four models and five seeds: 80 trained checkpoints.

## Where to start

The final analyses of chapters 4 and 5 are in `scripts/thesis/`, one module per block, each running on the four datasets. `scripts/thesis/cases.py` holds what the blocks share: loading of splits and checkpoints, the residual variants R0-R3, the evaluator and the checks.

| Thesis | Code |
| --- | --- |
| Short-head and long-tail split | `compute_head_tail` in `scripts/steering/item_steering_mvp.py`; the frozen partitions are in `config/thesis/jobs.json` |
| Additive directions and angular rotation | `scripts/steering/item_steering_mvp.py` |
| Attenuation of the popularity direction | `popularity_axis` and `attenuate_axis` in `scripts/steering/run_popularity_axis_attenuation.py`, `geometry` in `scripts/steering/run_covariance_aware_attenuation.py` |
| Explicit long-tail promotion | `scripts/steering/long_tail_steering.py` and `scripts/steering/run_explicit_long_tail.py` |
| Re-ranking with MMR and xQuAD | `scripts/steering/run_mmr_baseline.py` and `scripts/steering/run_xquad_baseline.py` |
| Personal residual between history and candidates, variants R0-R3 | `unit_step` in `scripts/steering/run_posthoc_discovery.py`, `scripts/steering/residual_stationarity.py`, `residual_block` in `scripts/thesis/cases.py` |
| Evaluation | `scripts/common/warprec_evaluation_adapter.py` |
| Backbone training | `scripts/training/train_publication_backbones.py` (BPR), `scripts/training/run_softmax_loss_tuning.py` and `scripts/training/run_softmax_selected_cpu.py` (softmax), `scripts/training/run_ml1m_mf_search300_cuda.py` (MF on MovieLens 1M), `scripts/training/run_popdcl_corrected.py` (PopDCL) |
| Ablation R0-R3: curves, replaced items, calibration | `scripts/thesis/dense_grid.py`, `list_changes.py`, `calibration_tv.py`, `personal_temperature.py` |
| Curves of every post-hoc method (chapter 5) | `scripts/thesis/curves.py`, summary at 0 and 5% loss in `summary.py` |
| Selection on validation and user cohorts (RQ2) | `scripts/thesis/selection_cohorts.py`, `cohort_deciles.py`, `user_shares.py` |
| Temperature, direction controls, candidates (section 5.4) | `scripts/thesis/temperature.py`, `direction_controls.py`, `candidates.py` |
| Norm or direction, angular plane | `scripts/thesis/norm_direction.py`, `angular_plane.py` |
| PopDCL against the four models (section 5.3) | `scripts/thesis/popdcl.py` |
| Stationarity of MF-softmax | `scripts/thesis/stationarity.py` |
| Audience step and its ablation A0-A4 | `scripts/exposure/` (below) |
| Figures, tables and numbers of chapters 4 and 5 | `scripts/thesis/figures.py`, `tables.py`, `numbers.py`; overview figure of RQ1 in `scripts/plots/plot_thesis_summary_rq1.py`; steering figures with the audience step in `scripts/exposure/thesis_steering_figures.py` |

## Figures, tables and numbers from the saved results

`results/thesis/` holds the tables written by the analysis blocks (one subfolder per block) and the curves of the exposure search (`results/thesis/exposure/`). Figures, tables and numbers are drawn from these files alone, without datasets or checkpoints:

```bash
.venv-warprec/bin/python -m scripts.thesis.figures --results results/thesis --out figures
.venv-warprec/bin/python -m scripts.plots.plot_thesis_summary_rq1 --results results/thesis --out figures/summary_aplt_ndcg.pdf
.venv-warprec/bin/python -m scripts.thesis.tables --results results/thesis
.venv-warprec/bin/python -m scripts.thesis.numbers --results results/thesis --check
.venv-warprec/bin/python -m scripts.exposure.thesis_steering_figures --study results/thesis/exposure --out figures
```

`numbers --check` recomputes every number of chapters 4 and 5 and compares it with `results/thesis/numbers/numbers.tsv`. The same commands accept a run directory of `scripts.thesis` in place of `results/thesis`.

## Setup

The code needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The main environment comes from `pyproject.toml`:

```bash
uv sync
```

Evaluation goes through a fork of [WarpRec](https://github.com/sisinflab/warprec), pinned in `config/warprec/fork_reference.json` at the commit that produced the results. WarpRec needs pandas 2 while the main environment uses pandas 3, so the fork lives in its own environment:

```bash
uv venv --python 3.12 .venv-warprec
uv pip install --python .venv-warprec/bin/python \
  'warprec[graph] @ git+https://github.com/val-2/warprec.git@e5d2919b48e773d8e75682ce2040afba25d422a9' \
  matplotlib seaborn plotly
```

`scripts/common/warprec_evaluation_adapter.py` checks that the installed WarpRec is that commit (from the package's `direct_url.json`). `WARPREC.md` lists the bugs in WarpRec that the fork fixes.

## Data

The datasets are not part of the repository. They go into `datasets/`:

| Dataset | Source | Preparation |
| --- | --- | --- |
| MovieLens 100K | [GroupLens](https://grouplens.org/datasets/movielens/100k/), `ml-100k.zip` | `python -m scripts.data.prepare_movielens --datasets movielens_100k` writes `datasets/movielens_100k.tsv` |
| MovieLens 1M | [GroupLens](https://grouplens.org/datasets/movielens/1m/), `ml-1m.zip` | `python -m scripts.data.prepare_movielens --datasets movielens_1m` writes `datasets/movielens_1m.tsv` |
| Amazon Video Games 2014 | [Amazon review data 2014](https://jmcauley.ucsd.edu/data/amazon/index_2014.html), ratings-only file `ratings_Video_Games.csv`, saved as `datasets/raw/ratings_Video_Games_2014.csv` | `.venv-warprec/bin/python -m scripts.data.prepare_amazon_video_games` (iterative 5-core) |
| LastFM | `data1.txt` and `test1.txt` of the [LightGCN release](https://github.com/gusye1234/LightGCN-PyTorch/tree/master/data/lastfm), saved in `datasets/raw/lastfm_lightgcn/` | `python -m scripts.data.prepare_publication_transfers` (provided test, random validation; run it after MovieLens 100K, since the same command also writes a MovieLens 100K split) |

`prepare_movielens` downloads the archives when they are missing and checks that each TSV has the sha256 of the file used in the thesis. The temporal splits of MovieLens 100K, MovieLens 1M and Amazon are built by `.venv-warprec/bin/python -m scripts.steering.run_posthoc_discovery --dataset <name> --phase prepare`: for every user with at least three ratings, the last 10% of the ratings in time go to test and the 10% before them to validation. The LastFM split keeps the provided test and moves about 12.5% of each user's training interactions, drawn at random, to validation. Every split folder has a `manifest.json` with the sha256 of `train.tsv`, `validation.tsv` and `test.tsv`; the same hashes are in `config/thesis/jobs.json`, and every analysis block checks them before reading a split. The split folders go into `artifacts/splits/<dataset>/` (copied or linked), with the dataset names of the manifest: `ml100k_temporal`, `ml1m_temporal`, `amazon_temporal`, `lastfm_provided`.

## Running the final analyses

`config/thesis/jobs.json` lists the 80 checkpoints with their dataset, model, seed, loss, hyperparameters, temperature, checkpoint sha256 and, for every dataset, the split hashes and the frozen long-tail partition. Paths in the manifest are relative to an artifact root (`--artifacts`, default `artifacts/`) with this layout:

```
artifacts/
  splits/<dataset>/{train,validation,test}.tsv
  checkpoints/<dataset>/<model>/s<seed>/best.pt         (MF-softmax also last.pt and training.tsv)
  baseline_lists/<dataset>/<model>/s<seed>/selected_rankings.npz
  popdcl/                                               (PopDCL fits and temperature selection)
```

`baseline_lists/` is optional: `scripts.thesis.baseline_lists` writes the top-20 lists of the models without intervention into the run directory, and the other blocks read them from there.

All blocks of one run share a run directory (`--run`) and write one subfolder each; a block reads the tables of earlier blocks from the same run directory and refuses to write into a non-empty subfolder. `--datasets` restricts a block to some of the four datasets, except `numbers` and `figures`, which need all four. The order is:

```bash
for block in baseline_lists dense_grid list_changes calibration_tv personal_temperature curves summary \
             selection_cohorts cohort_deciles user_shares temperature direction_controls candidates \
             angular_plane norm_direction popdcl stationarity; do
  .venv-warprec/bin/python -m scripts.thesis.$block --run runs/thesis
done
.venv-warprec/bin/python -m scripts.thesis.numbers --results runs/thesis --out runs/thesis/numbers/numbers.tsv
```

`popdcl` runs on MovieLens 100K, Amazon and LastFM, `stationarity` on the MF-softmax checkpoints (the thesis reports MovieLens 1M: `--datasets ml1m_temporal`).

## Exposure search and audience step

`scripts/exposure/` evaluates further long-tail exposure methods on the same checkpoints and the same evaluator. Each method is one file in `scripts/exposure/methods/`: the reference methods of the thesis (`ref_*`), literature baselines (`lit_*`) and the methods of the search (`xNNN_*`, numbered in the order they were tried). The audience step is `x084_fair_audience_uniform_candidates`; `scripts/exposure/registry.py` lists the methods compared in each table. `harness.py` evaluates a method on the 60 checkpoints of MovieLens 100K, Amazon and LastFM, `ml1m_audience_step.py` on the 20 of MovieLens 1M, and `audience_ablation.py`, `coverage_curves.py` and `cohort_metrics.py` compute the list measures of the ablation A0-A4. The harness reads the same manifest and artifact root as `scripts/thesis` (`THESIS_ARTIFACTS`) and writes under `THESIS_EXPOSURE_DIR`.

`scripts/exposure/document_figures.py`, `document_pc.py` and `document_random.py` draw the figures of the audience-step document from `results/thesis/exposure`.

## Layout

| Folder | Content |
| --- | --- |
| `scripts/thesis` | Final analyses of chapters 4 and 5, figures, tables and numbers |
| `scripts/exposure` | Exposure search, audience step and its ablation |
| `scripts/common` | Shared code for data loading, scoring and evaluation with WarpRec |
| `scripts/data` | Preparation of the datasets in `datasets/` from the raw files |
| `scripts/training` | Backbone training and hyperparameter searches |
| `scripts/steering` | Steering methods, re-ranking baselines and the earlier steering studies |
| `scripts/analysis` | Statistics and analyses of the saved curves and rankings |
| `scripts/plots` | Figures of the earlier studies |
| `scripts/checks` | Consistency checks on data, models and WarpRec |
| `config` | Job manifest, hyperparameter grid and WarpRec configurations |
| `results/thesis` | Saved tables of the final analyses and of the exposure search |

Every script runs as a module from the repository root. Scripts that import WarpRec run with `.venv-warprec/bin/python`, the others with `uv run python`. The scripts of the earlier studies in `scripts/steering`, `scripts/training` and `scripts/analysis` write their results under `experiments/` and read the checkpoints and rankings that earlier scripts saved there. Commands that replay a saved training or evaluation plan need the WarpRec commit recorded in that plan.
