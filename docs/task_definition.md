# A prospective onset task

The reference grid is 20 Hz (50 ms bins). At boundary t, forecast any qualifying onsets with frame starts in [t,t+P), using [t-H,t). Input histories H are 1, 2, 4 or 8 s. P is 200, 500 or 1000 ms. Defaults are 4 s, 500 ms and a 0.5 s stride after a 2 s warm-up. Alternative 25 Hz preparation rounds lengths to nearest frames, including a 12-frame default stride. The two directions of B3/B7/B10 traverse a completed history. B2 supports one-step state carry. Scores on reset windows do not demonstrate continuously carried streaming accuracy.

Official channel-specific VAD segment boundaries are rounded to the grid. A floor proxy is the latest exclusive speaker during the preceding second. For each VAD run of ≥100 ms with observable beginning and end, reject simultaneous starts. Either channel may trigger any output.

| Label | Reference rule |
|---|---|
| Hold | ≥150 ms mutual silence immediately before onset, floor speaker resumes alone |
| Shift | Same silence, opposite speaker starts alone |
| Overlap onset | Other speaker active immediately before and throughout the first 100 ms |
| Short listener | Floor belongs to the other speaker and new speech lasts 100–700 ms |

Reference duration can use information after the horizon, exclusively for judging onset identity. This creates right-censoring at recording boundaries. Retain all eligible windows, including those without any event. Multiple labels can be positive. Censored or unassigned onsets contribute no positives, a potential false-negative source. Overlap says nothing about interruption intent. Short speech can include agreement, hesitation or a failed floor bid. No semantic backchannel claim follows.

Model audio is low-pass filtered causally to 16 kHz and mixed 1:1. Twenty-four frame features include energy, autocorrelation pitch and change, confidence, heuristic voicing, positive spectral flux, run lengths and 16 log-Mel bands. Causal run lengths and derivatives retain pre-window context. Motion uses per-side rotation (3), gaze encodings (2), facial action values (24) and backward differences. Availability zeros invalid positions after normalization. Frame-end as-of selection includes one source-frame lag. Durations must agree within 120 ms at 30 or 29.97 fps. The temporal receptive field of Meta's visual estimator is unverified. Treat multimodal forecasts as offline feature-level experiments. Only the local audio front end has a directly testable causal prefix.

Noise is added to the floating-point waveform before feature extraction. Each completed frame scales its noise by sqrt(sum(signal²) / sum(noise²) × 10^(-SNR/10)). Silent frames stay silent. Recompute full-record achieved power ratio and reject drift over 0.0001 dB. This signal-modulated diagnostic preserves an amplitude envelope and understates steady background interference. It is distinct from active-speech calibrated stationary noise. No quantization or clipping. The stable corruption seed depends on recording, split and category. Never expose SNR or reference activity to the model.
