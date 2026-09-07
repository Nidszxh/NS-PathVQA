# NS-PathVQA

A research codebase for closed-vocabulary visual question answering on pathology images. The model combines pretrained visual and text encoders with scene concepts, query parsing, symbolic execution, and product-of-experts fusion.

**Checkpoint distinction:** the pre-canonical retained checkpoint used the **regex query parser, hard executor, and static PoE weighting (g=0.3)**. Its legacy config predates explicit parser/executor fields; loading maps it to regex/hard and disables the absent DSL module. It has no learned gate. Before the canonical run it was backed up to `checkpoints/best_model.pre_canonical.pt`. In this run workspace, `checkpoints/best_model.pt` is now the canonical seed-42 neuro-symbolic checkpoint (best epoch 22 of 33); checkpoints are gitignored and are not present in a fresh clone. The canonical results are 60.28% validation (3,773/6,259) and 60.01% test (4,032/6,719). Neither result establishes clinical reliability or state-of-the-art performance.


## PathVQA validation figures

[Pathology terms, image controls and answer confusion](outputs/figures/paper/evidence.pdf) · [Ablations, reliability and question types](outputs/figures/manuscript/manuscript.pdf)

![Accuracy across ten models by pathology term](outputs/figures/paper/answer_map.png)

Each row includes questions containing that word. A question can contribute to multiple rows. The canonical checkpoint followed a separate training protocol.

![Original and shuffled accuracy by question type with lost, gained and net correct answers](outputs/figures/paper/image_flow.png)

Circles show original accuracy and rust squares show shuffled accuracy. The right-hand columns count questions. Shuffling images cost the canonical model 1,210 correct answers and recovered 121 previously incorrect answers. The net loss was 1,089 of 6,259 validation questions. These controls measure sensitivity to image input. They cannot establish where the model looked.

![Canonical answer confusion](outputs/figures/paper/confusion.png)

On 85 validation questions with “liver” as the reference answer, the model predicted “hepatobiliary” 67 times. The benchmark scores these as distinct answers.

<details>
<summary>View all four manuscript panels</summary>

![Paired ablations](outputs/figures/manuscript/01_ablation.png)
![Image controls](outputs/figures/manuscript/02_controls.png)
![Confidence calibration](outputs/figures/manuscript/03_reliability.png)
![Question types](outputs/figures/manuscript/04_questions.png)

</details>

## Quick start

```bash
source ~/.zangestu/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
python train.py --debug
python evaluate.py --checkpoint checkpoints/best_model.pt --split val --num_workers 0
```

Full environment rules and commands: [AGENTS.md](AGENTS.md). Architecture, decisions, and history: [CHANGELOG.md](CHANGELOG.md). Research evidence, implementation audit, and outstanding experiments: [AUDIT.md](AUDIT.md). Master-run procedure and completed canonical record: [RUN.md](RUN.md). Selected aggregate figures are included on GitHub. Raw outputs are gitignored and paths in the run record refer to the local run workspace.

## Research readiness

The canonical seed-42 run is complete: bounded smoke, diagnostic training, early-stopped canonical training, full validation/test evaluation, four full-split image controls, paired cluster-aware analysis, and a release manifest. Results and paths are recorded in [RUN.md](RUN.md) and [AUDIT.md](AUDIT.md). The A–K coverage matrix (descriptive, single seed, validation-only) is partially complete: A–D finished on September 4, 2026, and E–I on September 7, 2026 (seed 42). Results are recorded in `outputs/ablation_todo.md` and `outputs/ablation_results_seed42_A-I.json`; J/K were not run by this agent (assigned to teammates). Expert adjudication and authorized PathMMU evaluation remain incomplete. No ablation run is currently active, and no files were staged or committed.

## Pipeline

```text
PathVQA data → preprocessing → PyTorch model → evaluation/artifacts → FastAPI/Docker
```

API endpoints and deployment details are documented in [AGENTS.md](AGENTS.md).
