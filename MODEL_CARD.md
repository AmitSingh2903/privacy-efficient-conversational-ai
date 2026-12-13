# Conversational forecasting models

Research use only. Outputs are marginal probabilities of four VAD-derived events within a specified horizon. The input is a completed paired observation window with standardized audio and motion features and availability flags. The system assumes access to two visual tracks. There is no active speaker identity inference or verification of listener intent.

B0 estimates empirical prevalence. B1 fits sigmoid linear heads on means, standard deviations, maxima and endpoints. B2 carries a unidirectional GRU state. B3 uses both directions. B4 uses temporal convolutions. B5 applies a positional Transformer encoder. B6 and B7 rank frames before uni- or bidirectional recurrence. B8 and B9 add non-private or private synthetic embeddings to B7 training. B10 uses learned modality weighting, motion and a training-only auxiliary task. It has no private generator by default.

Top-k selection means target budgets are fixed up to rounding. Gate scores are adaptive. Missed micro-cues, unreliable voice activity, overlapping positives and visual domain shift can all degrade predictions. Metrics measure proxy forecast quality only. No identity, intent, disability or emotion inference is supported. Do not deploy as an automatic decision-maker or live conversational interrupter.
