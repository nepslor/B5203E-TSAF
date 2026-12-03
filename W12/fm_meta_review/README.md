# Foundation models vs well-tuned forecasters: analysis for the W12 lesson

Code, data and figures behind the numbers in the Notion lesson
[Foundation models](https://app.notion.com/p/isaac-sene/Foundation-models-3bbdc1779d9b81aabc4ded84efaf8c18).
Every figure in the lesson, and every number it tags *Our analysis* or *Our experiment*, is recomputed here from:

- the per-dataset results of GIFT-Eval and fev-bench;
- the live scores of EnergyBench;
- two synthetic experiments in which the optimal forecast is known.

Numbers that the lesson quotes from papers carry their citation there and are not recomputed here.

## Layout

```
fm_meta_review/
├── download_data.sh   re-downloads the raw data (pinned versions, or --latest)
├── data/              raw data read by the scripts (17 MB, see "Data")
├── scripts/           analysis scripts, run in the order below
├── results/           CSV outputs of the scripts
└── figures/           the seven lesson figures, F1 to F7
```

## Run

Run everything from this folder, in the repository's uv environment:

```bash
for s in gift_inventory gift_analysis gift_audit fev_analysis eb_analysis eb_operators robust_resolution icl_experiment icl_experiment2 figures; do uv run python scripts/$s.py || break; done
```

- Most scripts finish in a few seconds.
- `icl_experiment.py` and `icl_experiment2.py` run Chronos-2 on the CPU and take about 5 minutes and 1 minute on a laptop. The first run downloads the Chronos-2 weights from Hugging Face.
- `figures.py` caches the forest-plot numbers in `results/forest.csv`. Delete that file to recompute them, including the bootstrap over EnergyBench days.

Re-running every script reproduced the CSVs in `results/` and the PNGs in `figures/` byte for byte (checked on 3 Dec 2026).

## What each script produces

| Script | Output in `results/` | Used in the lesson |
|---|---|---|
| `gift_inventory.py` | `gift_models.csv`: one row per GIFT-Eval entry, with its type and self-reported test leakage | leakage flags, F6, F7 |
| `gift_analysis.py` | `gift_leaderboard_recomputed.csv`: check against the public leaderboard<br>`gift_pairwise.csv`: each foundation model against each tuned model and the per-configuration oracle (geometric-mean ratio, 95% bootstrap interval, win rate)<br>`gift_configs.csv`: per-configuration ratios with dataset size and series length<br>`gift_natural_experiments.csv`: pairs of entries that differ in one respect | F1, F5, fact checks |
| `gift_audit.py` | `gift_consistency.csv`; also prints the flagged entries and the TurkForecast and Crossformer numbers | "Audit the leaderboard" |
| `fev_analysis.py` | `fev_rel_SQL.csv` and `fev_rel_MASE.csv`: error per task relative to seasonal naive<br>`fev_pairwise.csv`, `fev_subgroups.csv`, `fev_task_meta.csv` | F1, F2 |
| `eb_analysis.py` | `eb_relmae_by_target.csv`, `eb_relwis_by_target.csv`<br>`eb_paired.csv`: paired comparisons with day-bootstrap intervals | F3, P5 |
| `eb_operators.py` | `eb_vs_operators.csv`: models against the grid operators' own forecasts, on the same 46 days | "Live energy data" |
| `robust_resolution.py` | `gift_robustness.csv`, `fev_robustness.csv`<br>`gift_rank_intervals.csv`: rank intervals of the top 15 | F2, F7 |
| `icl_experiment.py` | `icl_experiment.csv`: error relative to the optimal forecast against context length | F4 (A), P2 |
| `icl_experiment2.py` | `icl_experiment2.csv`: five data-generating families, form unknown to the models | F4 (B), P3 |
| `figures.py` | `figures/f1_forest.png` to `figures/f7_rank_intervals.png`, plus `forest.csv` | F1 to F7 |
| `exercise_p2.py` | prints the numbers students should get in exercise 1 | Exercise |

Where each figure appears in the lesson:

- F1: Public benchmarks, zero-shot beats tuned
- F2: P1 Robustness, they win by not failing
- F3: Live energy data
- F4: P2 Short histories and P3 Unknown form, a controlled experiment
- F5: P4 Prior, not memory, what moves accuracy
- F6: The answer changed in 2025
- F7: Audit the leaderboard

## Data

| File or folder | Source | Version | Licence |
|---|---|---|---|
| `data/gifteval/results/` | `results/` of [SalesforceAIResearch/gift-eval](https://github.com/SalesforceAIResearch/gift-eval): `all_results.csv` and `config.json` of 177 entries | commit `40124b1`, 2 Dec 2026 | Apache-2.0 |
| `data/fev/results/` | `benchmarks/fev_bench/results/` of [autogluon/fev](https://github.com/autogluon/fev): 58 result files | commit `926e5a1`, 2 Dec 2026 | Apache-2.0 |
| `data/energybench/data_summary.json` | `data/summary.json` of [EnergyBench](https://energybench.foretec.co): daily live scores of every model | snapshot generated 3 Dec 2026, 13:14 UTC | CC BY 4.0, Genov, Martinez Alonso & Bergmeir |
| `data/gifteval_paper_table13.csv` | dataset sizes from Table 13 of the GIFT-Eval paper (Aksu et al., 2024, [arXiv:2410.10393](https://arxiv.org/abs/2410.10393)) | n/a | figures from the paper, cite it |

To refresh the data:

```bash
./download_data.sh data_new --latest
```

Then point the scripts at the new folder, for example `FM_DATA_DIR=data_new uv run python scripts/gift_analysis.py`. Without `--latest`, the script downloads the pinned versions above. EnergyBench is live, so a refreshed run will not match the lesson's numbers.

## Decisions that affect the numbers

- **Crossformer is excluded from the tuned deep models and from the oracle.** Its GIFT-Eval scores are internally inconsistent: on solar/H/long it reports CRPS 0.0048 with MASE 0.07, and on kdd_cup it has the best CRPS of all entries while its MASE is 9× worse (`gift_audit.py`). Keeping it would make the tuned deep models look better than the foundation models at long horizons.
- **"Oracle" means the best tuned model per configuration, chosen after seeing the test results.**
  - On GIFT-Eval it is the best of DeepAR, TFT, TiDE, N-BEATS, PatchTST, iTransformer and DLinear.
  - On fev-bench it is the best of LightGBM, CatBoost, PatchTST, TFT and DeepAR.

  No real forecaster can select this well.
- **Entries that self-report test leakage** (`testdata_leakage` in `gift_models.csv`) are drawn hollow in F6 and left out of the rank intervals in F7, which cover the 94 non-agentic foundation models without leakage.
- **Aggregation and intervals.** Ratios are aggregated with the geometric mean. The 95% intervals come from resampling datasets (GIFT-Eval, fev-bench) or days (EnergyBench).
