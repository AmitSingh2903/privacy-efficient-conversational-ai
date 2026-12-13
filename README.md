# Privacy-Preserving and Resource-Efficient Conversational AI: A Review of Sparse Sequence Modeling, Imbalanced Data Generation, and Noisy Turn-Taking

**Author: Amit Singh**

[GitHub repository](https://github.com/AmitSingh2903/privacy-efficient-conversational-ai) · [Software citation](CITATION.cff)

![Python](https://img.shields.io/badge/Python-3.10%2B-275376) ![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-d94b32) ![Study](https://img.shields.io/badge/Study-exploratory%20pilot-146151)

Research framework investigating sparse recurrent computation, privacy-preserving embedding augmentation, class imbalance and noise-robust multimodal conversational forecasting.

Research manuscript in preparation. This repository contains the accompanying implementation, experimental framework and reproducibility artifacts.

## Research overview and problem statement

Can a forecasting model skip most recurrent updates without missing brief conversational cues? A single microphone combines speakers, visual features can be absent, and rare events contribute little to an unweighted training objective. We study these constraints on completed **four-second histories**, forecasting onsets over the **next 500 ms**.

The strongest result is a caution about computational efficiency. At 0 dB, the enhanced model and the dense bidirectional GRU achieved similar mean average precision across two focal events. The dense model ran faster on our GTX 1650. A periodic frame schedule came close to learned selection in a single-seed comparison.

## Research motivation and foundational papers

- [Di Salvo, Nguyen and Ledig (2025)](https://arxiv.org/abs/2507.02671) discuss imbalance and fixed sampling variance in private embedding synthesis. We compare class-specific and unit variance in a secondary experiment.
- [Yin et al. (2026)](https://arxiv.org/abs/2603.02226v1) investigate selective state updates. We rank complete frames within the observed history and run both directions only on selected frames.
- [Berner et al. (2026)](https://arxiv.org/abs/2609.14666) study multimodal Voice Activity Projection using separate audio channels. We evaluate a mono mixture with visual motion.
- [O’Connor Russell and Harte (2025)](https://www.isca-archive.org/interspeech_2025/oconnorrussell25_interspeech.html) already examine the benefits and limits of visual information under acoustic degradation. Their work motivates unseen-noise controls.

## Research questions

The [experiment registry](docs/experiment_registry.md) maps seven questions to comparisons. The two primary questions concern disproportionate losses on overlap and short listener speech as recurrent updates decrease, and the value of reliability-aware ranking at a fixed update budget. Secondary questions cover dense versus selective recurrence, modality contributions, augmentation, generator privacy and generalization.

## Architecture and methodology

![Audio and visual features feed a reliability gate, chronological selection, a bidirectional GRU and four sigmoid outputs](figures/pilot/01_architecture.png)

Audio features come from a mono mixture. Availability masks and backward feature differences describe visual cues. B10 ranks frames using learned modality weights and a training-only auxiliary objective. The recurrent encoder processes 28 of 80 frames. B3 processes all frames. B7 uses a simpler learned selector. B8 and B9 add conditional generation to B7 during training. The [model card](MODEL_CARD.md) describes all eleven model families, including a streaming baseline.

A frame-level Gaussian diagnostic tests clean, 20, 10, 5 and 0 dB audio. Signal-dependent scaling preserves the speech envelope. Each model sees the same evaluation windows and corruptions. Read the [task definitions](docs/task_definition.md) for temporal boundaries, labels and SNR calibration.

## Data and real-world pilot

We used [Meta Seamless Interaction](https://github.com/facebookresearch/seamless_interaction) naturalistic recordings from the official training pool. Of 96 pairs, 94 passed duration and alignment checks. The retained 5.3544 hours cover 188 distinct vendor-scoped participant codes. We split connected groups into 66 training, 14 validation and 14 local evaluation conversations before making windows. The official test set remained unused.

Among 37,424 windows, 3,161 had hold onsets, 661 shifts, 1,280 overlap onsets and 921 short listener events. Labels can co-occur. Short listener speech is a voice-activity proxy. Overlap does not establish interruption intent. See the [dataset card](DATASET_CARD.md), [access instructions](data/README.md) and [label audit](docs/label_quality_report.md). No participant recordings, private features, review packets or per-window predictions are distributed.

### Primary results at 0 dB

The endpoint averages the two average precision (AP) scores for overlap onset and short listener speech. Higher values indicate better ranking.

| Model | Seed 42 | Seed 123 | Mean AP | Recurrent steps |
|---|---:|---:|---:|---:|
| B3 dense BiGRU | 0.04643 | 0.04155 | 0.04399 | 80 |
| B7 standard selective | 0.03851 | 0.03840 | 0.03846 | 28 |
| B10 reliability-aware | 0.04571 | 0.04184 | 0.04378 | 28 |

![Focal-event AP by signal-to-noise condition for the pilot at seed 42](figures/pilot/05_rare.png)

[Per-run pilot results](results/pilot/report.md) · [Event metrics](results/pilot/table3.csv) · [Development ablations](results/development/report.md)

### Statistical analysis and negative findings

A paired bootstrap resampled 14 evaluation groups 2,000 times. The B10 minus B7 difference was **+0.00532 AP** with a 95% interval from −0.00195 to +0.01460 and Holm-adjusted p = 0.202. The interval includes zero. The differential-loss contrast was +0.09939 AP, opposite to the predicted penalty. Shift was rarer than either prespecified focal event.

At seed 42, periodic selection scored 0.04565 AP, close to B10 at 0.04571. B10 missed 103 of 115 short-listener positives at the validation-selected threshold. See the [analysis plan](docs/statistical_analysis_plan.md), [paired results](results/pilot/statistics.json) and [error analysis](docs/error_analysis.md).

### Computational efficiency

At seed 42 the GTX 1650 recorded median single-window latency of 2.24 ms for B3, 3.66 ms for B7 and 3.39 ms for B10. B10 used 65% fewer recurrent steps and peaked at 78.1 MiB of allocated PyTorch tensor memory. Ranking and gathering still require work. The shared-workstation [measurements](results/pilot/table7.csv) exclude preprocessing and cannot establish energy savings.

### Privacy analysis

The conditional generator protects replacement of one fixed embedding-label record under the [stated assumptions](docs/privacy_analysis.md). The encoder, downstream classifier and participant are outside this guarantee. Independent fits require composition. In the two-group development evaluation at 0 dB, class weighting reached 0.05970 AP and the learned private generator at ε = 4 reached 0.02214. [Aggregate utility results](results/development/privacy_utility.csv) cover ε = 1, 2, 4, 8 and 16. The data provide little support for preferring synthesis.

## Historical synthetic experiment

This separate diagnostic classifies completed templates with four mutually exclusive labels. Its accuracy does not measure anticipation on recorded conversations.

| Historical accuracy | Clean | 10 dB | 0 dB |
|---|---:|---:|---:|
| Dense BiGRU | 91.33% | 91.17% | 90.50% |
| Sparse BiGRU | 98.50% | 98.67% | 97.17% |
| With private augmentation | 98.83% | 98.83% | 96.00% |

[Original CSV](results/benchmark_results.csv) · [Rerun](results/reproduction/legacy.csv) · [Reproduction notes](docs/original_results_verification.md)

## Installation and reproducibility

Run in Windows PowerShell with Python 3.10. The CUDA 11.8 wheel was used on the GTX 1650. For CPU-only use, substitute the PyTorch CPU wheel index.

```powershell
git clone https://github.com/AmitSingh2903/privacy-efficient-conversational-ai.git
Set-Location privacy-efficient-conversational-ai
py -3.10 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
& $python -m pip install -r requirements.txt
& $python -m pytest -q
& $python src/benchmark.py --output results/reproduction/new_legacy.csv
```

After reviewing the [dataset terms](data/README.md), run `& $python -m scripts.reproduce --profile pilot --download` to acquire the selected subset and reproduce the pilot. The [reproduction guide](REPRODUCIBILITY.md) covers local caches, ablations, independent checks and device options. The tests use fixtures and do not require the corpus.

## Limitations and future research

The pilot uses two primary seeds, two epochs, a limited training-pool subset and heuristic labels. Visual extractor lookahead remains unverified. There is no independent human annotation, external replication or directly comparable VAP reproduction. Priorities are a blinded label review, a temporal support audit, an isolated efficiency benchmark, held-out environmental noise and five-seed evaluation on larger independent groups. [Next experiments](docs/remaining_work.md) · [Ethics](ETHICS.md)

## References and author information

See [the literature review](docs/literature_review.md) and [BibTeX entries](references.bib). Cite the accompanying software using [CITATION.cff](CITATION.cff).

**Amit Singh** · [AmitSingh2903 on GitHub](https://github.com/AmitSingh2903)
