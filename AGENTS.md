# PathVQA — Agent Guide

> Working rules only. `README.md` = quick start; `CHANGELOG.md` = system reference/decisions/history; `AUDIT.md` = evidence ledger; `RUN.md` = master-run protocol. If docs disagree, `CHANGELOG.md` wins; if docs disagree with code, trust the code.

## Hard rules

- Activate the venv first: `source ~/.zangestu/bin/activate` (Python 3.12; system Python has no torch).
- Run from the repo root. `train.py`, `evaluate.py`, `serve.py` resolve `data/`, `checkpoints/`, `logs/`, `outputs/` relative to cwd.
- Never `git add`, `commit`, or `push` unless the user explicitly asks in that message.
- No new dependencies without justification. `requirements.txt` is the pinned local runtime truth; CI installs `uv pip install --system -e ".[dev]"`, which can drift from those pins.
- Use `--debug` for iteration; never start a full training run or A–K matrix without asking. `--debug` alone redirects checkpoints to `checkpoints/debug/`; `--config FILE --debug` only flips the debug flag and keeps the config's paths.
- Preserve neuro-symbolic fusion. Neural-only must remain an ablation (`--ablation I` or `--no-symbolic`), not a replacement architecture.

## Setup and verification

```bash
source ~/.zangestu/bin/activate
uv pip install -r requirements.txt
uv pip install -e .                 # once per env; provides pathvqa.*

ruff format --check .               # CI gate
ruff check .                        # CI gate
mypy src/                           # strict
pytest -q --basetemp=scratch/pytest # full suite; addopts enforces >=80% coverage

# iteration subset
pytest --no-cov -q tests/test_ablation.py tests/test_audit_regressions.py
```

- Always pass `--no-cov` for subsets; the global `addopts` coverage gate otherwise fails.
- Integration tests save real checkpoints (~1.4 GB each) under pytest's basetemp; `scratch/pytest` is gitignored. Delete it when done.
- Tests instantiate real CLIP/DistilBERT encoders; first run needs network or a populated HF cache. `pathvqa_dataset.py` defaults `HF_HOME` to `data/hf-cache` before importing `datasets`.
- 16 modules have `__main__` smoke guards. Quick checks: `python -m pathvqa.symbolic.executor`, `python -m pathvqa.models.pathvqa_model`, plus `models/{fusion,ema}`, `models/visual/visual_encoder`, `models/question/question_encoder`, `symbolic/{scene_parser,query_parser,dsl,ltn}`, `utils/{config,interpretability,seed,logging_utils}`, `data/{dataset_adapter,pathvqa_dataset}`.

## Entry points and exact commands

```bash
# training
python train.py --debug                 # 500 train/100 val, batch=16, 5 epochs -> checkpoints/debug/
python train.py --config FILE [--debug] # config JSON; overrides re-applied after resume
python train.py --no-symbolic
python train.py --resume auto           # newest checkpoints/checkpoint_epoch_*.pt
python train.py --resume checkpoints/checkpoint_epoch_N.pt
python train.py --experiment NAME       # outputs/<NAME>.json + logs/<NAME>/train.log
python train.py --ablation A            # A-K; matrix in pathvqa/utils/ablation.py
python train.py --weighting-strategy static|learned
python train.py --deterministic         # best-effort; attention backward can still be nondeterministic

# evaluation
python evaluate.py --checkpoint checkpoints/best_model.pt --split val --num_workers 0
python evaluate.py --checkpoint CKPT --split test [--max_samples N] [--output FILE] \
  [--config FILE] [--ablation A-K] \
  [--image_condition actual|blank|shuffled|image_only] \
  [--intervention none|probe|attribution|counterfactual|all]

# API
python serve.py --checkpoint checkpoints/best_model.pt [--host HOST] [--port PORT]
docker compose up --build             # :8000, NVIDIA runtime, checkpoints mounted read-only
```

- `evaluate.py` defaults to `outputs/eval_<checkpoint>_<split>[_<ablation>][_<condition>].json`; it does not clobber canonical artifacts by default.
- API endpoints: `GET /health`, `GET /model/info`, `POST /predict`, `POST /predict/explain`; `CHECKPOINT_PATH` selects the checkpoint in Docker/serve.
- `data.num_workers=6` can fail in locked-down containers. Evaluation has `--num_workers 0`; for training, override in a config JSON.

## Research scripts and protocol

```bash
python scripts/run_ablations.py --seeds 42 --ablations A B C D E F G H I J K \
  --output outputs/ablation_results_seed42.json
python scripts/analyze_ablations.py --aggregate outputs/ablation_results_seed42.json \
  --reference A_regex_hard_static --output outputs/ablation_analysis.json \
  --markdown outputs/ablation_analysis.md
python scripts/run_image_dependence.py --checkpoint CKPT --split val \
  --output-dir outputs/image_dependence [--num-workers 0] [--seed 42] [--bootstrap-samples 10000]
python scripts/analyze_image_dependence.py --actual A.json --blank B.json \
  --shuffled C.json [--image-only D.json] --output FILE
python scripts/export_expert_review.py --predictions outputs/final_repro_val.json \
  --out-dir outputs/final_expert_review
python scripts/evaluate_pathmmu.py --checkpoint CKPT --data-json JSON --image-dir DIR --output FILE
python scripts/select_recipe.py --aggregate FILE [--output outputs/frozen_recipe.json] \
  [--criterion mean|mean_minus_std] [--min-seeds 2]
python scripts/release_manifest.py [--output FILE]
python scripts/generate_paper_figures.py --eval-results FILE --out-dir outputs/figures
```

- A–H are the parser × executor × gate factorial; I = neural-only, J = no LTN, K = no LTN/aux. Definitions live in `pathvqa/utils/ablation.py`.
- The A–K matrix is seed 42, deterministic, full data, validation-only, and **descriptive**; it cannot support variant-effect claims. As of September 7, 2026, A–I completed (A–D Sep 4, E–I Sep 7) and J/K were assigned to teammates (not run by this agent) — see `outputs/ablation_todo.md` / `RUN.md` §5. `scripts/select_recipe.py` refuses to freeze a recipe from fewer than two completed seeds; keep test data untouched until selection.
- `run_ablations.py` defaults to `--keep-checkpoints best+last` (~2.6 GB/run) and deterministic mode; it records failures and does **not** auto-resume interrupted runs. Use `df -h .` before a full matrix.
- `generate_paper_figures.py --mock` is watermarked and not evidence. PathMMU must report label coverage; expert-review estimates are stratum-weighted.

## Architecture and invariants

- Entry points: `train.py`, `evaluate.py`, `serve.py`. Package: `src/pathvqa/data` (HF loader/cache + ontology regions), `models` (`NeuroSymbolicPathVQA`, `build_model`, fusion, EMA, encoders), `symbolic` (scene/query parsers, diff executor/DSL, routing, PoE, LTN/aux/ontology losses), `utils` (config, A–K ablation, metrics/conformal, interventions), `api` (FastAPI).
- Checkpoints require `torch.load(..., weights_only=False)` because they pickle `Config`. They store config, vocab/region mappings, EMA/optimizer/scheduler/scaler state and early-stop state, but **no RNG state**. On resume the checkpoint config wins, then explicit CLI overrides are re-applied.
- `backfill_config()` detects missing fields from the instance `__dict__`, not `hasattr`. `migrate_legacy_scene_head()` drops `scene_parser.density_classifier.*`. `is_pre_dsl_checkpoint()` disables the DSL; never “fix” that warning by random-initializing DSL weights.
- Evaluation and API load the EMA snapshot when present. `evaluate.py --config` may override non-architecture fields (including `image_size`, batch, cache, sample limits), but `_ARCHITECTURE_FIELDS` and `data.norm` are pinned to the checkpoint with a warning. Applying `--ablation` to a checkpoint without the required modules intentionally fails at `load_state_dict`.
- All fusion goes through `SymbolicFusionEngine` (`symbolic/poe.py`): `log p = (1-g)·log p_neural + g·log p_symbolic`, with NLLLoss on fused log-probs. Never reimplement it locally. Size `soft_target` from `len(region_names)`, never `config.symbolic.num_regions`.
- Fusion is per row: identity/location rows use the scene parser's region-answer distribution; count rows without DSL, yes/no rows whose target is not a region, and unmapped attribute rows write no evidence, keep `log p_neural`, and report `trace["symbolic_used"][i] == False`.
- DSL output is log evidence with a finite `-30` mask floor and float32 buffer; count candidates come from the answer vocabulary (`count_answer_values`). Raw `[0,1]` scores would be inverted by `log_softmax`.
- With `symbolic.query_parser="learned"`, the hard executor consumes argmax qtype and the soft target with abstention: explicit null class abstains when `null_probability >= max_region_prob`; older checkpoints without it accept a region only when `prob > max(chance + 0.05, 0.5)`, else clear non-region targets. DSL is recompiled for the effective qtype/target. Do not silently execute regex queries in that configuration.
- AMP/CUDA: cast `scatter_add_` sources to the buffer dtype; yes/no auxiliary BCE promotes presence probabilities to float32 before clamp/loss (regression tests in `tests/test_audit_regressions.py`).
- `NeuroSymbolicPathVQA.forward(use_multiscale=None)` inherits construction config; passing explicit `False` silently disables the crop branch.

## Data, paths, and config gotchas

- PathVQA is pinned to HF revision `1685832883334b5bb5beaf4e4b333fdeecaa4ad9` of `flaviagiammarino/path-vqa`. The answer vocab comes from the train split; `<UNK>` is ~14% of val/test. `checkpoints/`, `data/`, `logs/` and raw predictions are gitignored. A fresh clone includes aggregate publication figures.
- Images are mixed CMYK/RGB/L; keep `.convert("RGB")`. The uint8 tensor cache lives in `data/cache/`, keyed by `(image_size, norm, TRANSFORM_VERSION)`; bump `TRANSFORM_VERSION` when preprocessing changes. RandAugment is train-only and applied on uint8 before float/normalize.
- `build_region_names()` derives regions from the answer vocab, so checkpoints are dataset-dependent.
- `PathConfig.best_model_path` is independent of `checkpoint_dir`; tests/scripts redirecting checkpoints must set both.
- Debug runs write only under `checkpoints/debug/` and `Trainer._should_write_baseline()` suppresses `outputs/<name>.json`.
- Non-obvious defaults: batch 32 / workers 6, image 224×224, `norm="clip"`, PLIP `vinid/plip` + DistilBERT, symbolic learned parser + differentiable executor + static gate 0.3, qtype warmup 3 epochs / 0.1, LTN 0.1, `deterministic=False`.
- In this local workspace, `checkpoints/best_model.pre_canonical.pt` is the legacy regex/hard/static reproduction and `checkpoints/best_model.pt` is the canonical seed-42 checkpoint; do not mix their configs. Details and metrics: `README.md`, `RUN.md`, `AUDIT.md`.


## PathVQA validation figures

[Pathology terms, image controls and answer confusion](outputs/figures/paper/evidence.pdf) · [Ablations, reliability and question types](outputs/figures/manuscript/manuscript.pdf)

Seed 42 validation only. The vocabulary heatmap uses overlapping exact word matches. The paired accuracy plot aligns original and perturbed predictions by row, gold answer and image cluster. The calibration panel uses raw confidence. The intervals describe image sampling within one seed. Keep raw predictions, review images and checkpoint files local.
