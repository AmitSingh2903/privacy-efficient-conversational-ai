# Conversational forecasting results for development

Exploratory estimates on naturalistic training-pool groups.
No independent semantic annotation. AP is averaged over overlap and short listener speech.

| Arm | Seed | Clean AP | 0 dB AP | Median ms |
|---|---:|---:|---:|---:|
| B0 | 42 | 0.01953 | 0.01953 | 0.304 |
| B1 | 42 | 0.02111 | 0.02125 | 0.458 |
| B10 aux=0.0 | 42 | 0.02152 | 0.01853 | 6.729 |
| B10 separate=True | 42 | 0.01880 | 0.02205 | 3.948 |
| B10 | 42 | 0.02384 | 0.01823 | 4.266 |
| B10 horizon=200 | 42 | 0.00722 | 0.00638 | 5.337 |
| B10 missing=audio | 42 | 0.02064 | 0.02064 | 4.719 |
| B10 train_snrs=['clean', 20, 10, 5, 0] | 42 | 0.02350 | 0.01765 | 5.707 |
| B10 horizon=1000 | 42 | 0.05104 | 0.03705 | 4.920 |
| B10 missing=visual | 42 | 0.03198 | 0.02084 | 3.788 |
| B10 modality=audio | 42 | 0.01804 | 0.01611 | 5.157 |
| B10 modality=visual | 42 | 0.02439 | 0.02439 | 3.866 |
| B2 | 42 | 0.02461 | 0.02506 | 1.301 |
| B3 | 42 | 0.02711 | 0.02760 | 2.025 |
| B4 | 42 | 0.03500 | 0.02784 | 1.806 |
| B5 | 42 | 0.03440 | 0.03457 | 4.003 |
| B6 | 42 | 0.02107 | 0.03327 | 2.740 |
| B7 budget=0.5 | 42 | 0.01698 | 0.01934 | 2.719 |
| B7 budget=0.1 | 42 | 0.01874 | 0.02620 | 3.143 |
| B7 augment=weighted | 42 | 0.05889 | 0.05970 | 2.664 |
| B7 budget=0.75 | 42 | 0.02020 | 0.01789 | 2.449 |
| B7 gate=energy | 42 | 0.05073 | 0.05068 | 2.099 |
| B7 gate=random | 42 | 0.01932 | 0.02665 | 2.631 |
| B7 augment=focal | 42 | 0.01750 | 0.02344 | 3.042 |
| B7 gate=periodic | 42 | 0.02502 | 0.02683 | 2.317 |
| B7 augment=oversample | 42 | 0.01998 | 0.02625 | 4.133 |
| B7 budget=1.0 | 42 | 0.03149 | 0.02908 | 3.516 |
| B7 budget=0.2 | 42 | 0.02363 | 0.03109 | 2.835 |
| B7 | 42 | 0.01716 | 0.02216 | 2.893 |
| B8 augment=cvae | 42 | 0.01695 | 0.02211 | 3.715 |
| B8 augment=cvae variance=fixed | 42 | 0.01696 | 0.02215 | 3.123 |
| B9 augment=private | 42 | 0.01701 | 0.02214 | 2.975 |
| B9 augment=private epsilon=2 | 42 | 0.01695 | 0.02212 | 4.530 |
| B9 augment=private epsilon=16 | 42 | 0.01695 | 0.02211 | 4.005 |
| B9 augment=private variance=fixed | 42 | 0.01700 | 0.02214 | 3.310 |
| B9 augment=private epsilon=8 | 42 | 0.01691 | 0.02211 | 4.928 |
| B9 augment=private epsilon=1 | 42 | 0.01703 | 0.02213 | 4.830 |

Paired analysis status is insufficient independent groups. See statistics.json for contrasts.
Only aggregate results are included. Per-window predictions and training diagnostics stay local.
