# Historical synthetic benchmark

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-ee4c2c) ![Windows](https://img.shields.io/badge/Windows-GTX%201650-26734d)

## Research Motivation & Papers Considered

We considered these three papers while researching this project. This repository attempts to address their individual limitations under one unified architecture for classifying completed conversational windows. The proposed fixes are hypotheses tested on simulated features.

1. **Ledig et al. (2025)** — [*Embedding-Based Federated Data Sharing via Differentially Private Conditional VAEs*](https://arxiv.org/html/2507.02671v1) (Di Salvo, Nguyen & Ledig).
   - **Limitation addressed.** Severe label imbalance can hurt embedding generation. The paper describes fixed unit variance when sampling embeddings.
   - **Our fix.** A differentially private conditional VAE (DP-CVAE) learns a class-specific latent prior variance $\sigma_c^2$ and a separate decoder variance per class to synthesize rare events while limiting disclosure about individual training embeddings.
2. **Bohte et al. (2026)** — [*Efficient Sparse Selective-Update RNNs for Long-Range Sequence Modeling*](https://arxiv.org/html/2603.02226v1) (Yin et al., including Bohte).
   - **Limitation addressed.** The causal selective-update GRU cannot use post-cue context that may disambiguate a short pause.
   - **Our fix.** `BiSparseRNN` skips redundant frames and updates both forward and reverse states on salient multimodal cues. This requires the full window and precludes live causal prediction.
3. **Skantze et al. (2026)** — [*Exploring Multimodal Turn-Taking Cues in Face-to-Face Conversation using Voice Activity Projection*](https://arxiv.org/html/2609.14666v1) (Berner et al., including Skantze).
   - **Limitation addressed.** The study used clean, separate channels. We investigate possible degradation with noisy single-channel audio and poor recognition of rare interruptions, backchannels and hesitant holds as follow-up questions.
   - **Our fix.** Fuse smoothed audio with head and gaze cues, then augment underrepresented classes with differentially private synthetic sequence embeddings.

The privacy budget applies only to the embedding generator under the assumptions below. The encoder and downstream classifier train on ordinary data.

## Measured benchmark

One default run on Windows with a GeForce GTX 1650 (4 GB), Python 3.10.0 and PyTorch 2.7.1+cu118. PyTorch reported 49.2 MiB of peak allocated tensor memory, excluding CUDA context, driver and allocator overhead. All nine rows come from [the measured CSV](../results/benchmark_results.csv).

| mode | snr | accuracy_pct | macro_f1 | rare_class_f1 | state_update_pct | privacy_epsilon | avg_latency_ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_dense_rnn | clean | 91.33 | 0.6163 | 0.2683 | 100.00 | N/A | 0.010025 |
| baseline_dense_rnn | 10dB | 91.17 | 0.6069 | 0.2500 | 100.00 | N/A | 0.010835 |
| baseline_dense_rnn | 0dB | 90.50 | 0.6583 | 0.3655 | 100.00 | N/A | 0.008773 |
| bi_sparse_rnn_only | clean | 98.50 | 0.9637 | 0.9404 | 32.50 | N/A | 0.023027 |
| bi_sparse_rnn_only | 10dB | 98.67 | 0.9684 | 0.9492 | 32.50 | N/A | 0.020058 |
| bi_sparse_rnn_only | 0dB | 97.17 | 0.9334 | 0.8923 | 32.50 | N/A | 0.018903 |
| dp_sparse_turntaking | clean | 98.83 | 0.9732 | 0.9582 | 32.50 | 6.3496 | 0.026999 |
| dp_sparse_turntaking | 10dB | 98.83 | 0.9736 | 0.9590 | 32.50 | 6.3496 | 0.024545 |
| dp_sparse_turntaking | 0dB | 96.00 | 0.9085 | 0.8465 | 32.50 | 6.3496 | 0.019749 |

**What changed.** Augmentation raised rare-class F1 by 0.0178 on clean audio and 0.0098 at 10 dB compared with the same sparse encoder alone. At 0 dB it lowered rare-class F1 by 0.0458. The sparse encoder used 67.5% fewer recurrent steps, yet the dense GRU was faster on this hardware. Both sparse modes have the same inference path, so differences in their timing are run-to-run variation.

**How to read the table.** Macro F1 averages all four class F1 scores equally. Rare-class F1 averages classes 2 and 3, each with 30 test examples. State updates count GRU input frames per direction. Latency is the amortized encoder and classifier time per window across ten warmed, synchronized passes in batches of up to 128, excluding transfers and training. Single-window response time can differ.

This is a single synthetic-data experiment. It cannot establish performance on recorded conversations or isolate the contribution of learned variance from augmentation as a whole.

## Quickstart on Windows

Run in PowerShell from the repository. Python 3.10 x64 was used for the dedicated environment. For a fresh install with the GTX 1650, run the first block once. If the environment already exists, skip to the second block.

```powershell
$basePython = "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe"
& $basePython -m venv .venv
$python = '.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
& $python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
& $python -m pip install -r requirements.txt
```

```powershell
$python = '.venv\Scripts\python.exe'
& $python -m pytest -q
& $python src/benchmark.py --output results/reproduction/new_legacy.csv
```

The default selects CUDA when available. Use `--device cpu` for a busy GPU or `--device cuda` to require CUDA. For a short run, append `--epochs 1 --train-size 200 --test-size 100 --output results/smoke.csv`. The script prints CSV to stdout, device details to stderr and writes [benchmark_results.csv](../results/benchmark_results.csv) by default.

## Architecture

```mermaid
flowchart TD
    A[40 frames of mono energy, pitch and pause] --> F[Five-frame audio smoothing]
    F --> M[Multimodal fusion]
    V[Head motion and gaze] --> M
    M --> G[Learned gate selects 13 frames in time order]
    G --> R[Bidirectional GRU]
    R --> E[32-dimensional sequence embedding]
    E --> H[Linear four-class classifier]
    E -->|Training only| C[DP-CVAE with class-specific variances]
    Y[Training labels] --> C
    C -->|Synthetic minority embeddings during training| H
    A --> D[Dense baseline BiGRU on all frames]
    V --> D
    D --> B[Baseline classifier]
```

- **Data.** Each split contains 75% normal speech/holds, 15% clean shifts, 5% interruptions/overlaps and 5% backchannels/hesitant cues. Gaussian noise is scaled to the desired signal-to-noise power ratio across each window's three standardized audio features. This simulates feature corruption, without waveform processing or a second microphone. Visual cues stay unchanged.
- **Sparsity.** A small network scores each frame from cues and deviations from the window mean. A straight-through gradient trains the ranking. A fixed top-k budget controls how many frames reach the GRU. Skipped frames incur no recurrent steps, though scoring still runs on the entire window. Both directions see the same chronological selection.
- **Comparison.** Each encoder trains for 10 epochs on 2,000 events, with one of three SNRs per event. Evaluation uses 600 independent events, each rendered at all three SNRs. Seeds are 42 and 43. Both sparse modes share the frozen encoder and the initial classifier. Each classifier gets 10 further full-batch steps. The full model adds 1,200 shifts and 1,400 examples of each rare class to reach 1,500 per class. Inference uses only the encoder and classifier.

## Privacy accounting and scope

The CVAE uses a diagonal Gaussian posterior, a zero-mean class-dependent Gaussian prior and a Gaussian decoder. Both the KL term and sampling use the learned prior variance. The reconstruction likelihood and generated embeddings use the learned decoder variance. A class-specific center gives each label a direct path to the decoder output.

Each of 50 full-batch steps clips the joint per-example gradient to L2 norm $C=1$ in chunks of 128. Replacing one embedding-label pair changes the sum by at most $2C$. Independent Gaussian noise with standard deviation $2C m$ is added to each coordinate before averaging and applying Adam. With noise multiplier $m=6$ and $T$ steps, [Gaussian zCDP composition and conversion](https://arxiv.org/abs/1605.02065) give

$$\rho = T/(2m^2), \qquad \epsilon = \rho + 2\sqrt{\rho\log(1/\delta)}, \qquad \delta=10^{-5}.$$

The bound covers one generator fit on a fixed-size embedding dataset with a fixed encoder and public generation counts. The three SNR rows reuse that fit. Releasing multiple fits would require composition. The generator uses a separately seeded PyTorch noise stream, so reruns can vary. This is a research implementation without hardened randomness or a floating-point privacy audit. No end-to-end or speaker-level privacy guarantee applies to this benchmark. `N/A` indicates no private generator.
