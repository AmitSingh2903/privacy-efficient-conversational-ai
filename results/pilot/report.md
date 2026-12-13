# Conversational forecasting results for pilot

Exploratory estimates on naturalistic training-pool groups.
No independent semantic annotation. AP is averaged over overlap and short listener speech.

| Arm | Seed | Clean AP | 0 dB AP | Median ms |
|---|---:|---:|---:|---:|
| B0 | 42 | 0.02281 | 0.02281 | 0.601 |
| B1 | 42 | 0.03928 | 0.03945 | 0.881 |
| B10 modality=visual | 42 | 0.04081 | 0.04081 | 5.971 |
| B10 | 123 | 0.04226 | 0.04184 | 5.204 |
| B10 modality=audio | 42 | 0.04465 | 0.04486 | 4.449 |
| B10 | 42 | 0.04914 | 0.04571 | 3.391 |
| B2 | 42 | 0.04686 | 0.04348 | 3.388 |
| B3 | 42 | 0.04843 | 0.04643 | 2.245 |
| B3 | 123 | 0.04096 | 0.04155 | 1.706 |
| B6 | 42 | 0.04599 | 0.04288 | 5.429 |
| B7 | 42 | 0.04089 | 0.03851 | 3.664 |
| B7 gate=random | 42 | 0.04120 | 0.04533 | 4.719 |
| B7 | 123 | 0.04224 | 0.03840 | 3.185 |
| B7 gate=periodic | 42 | 0.04949 | 0.04565 | 3.493 |
| B7 gate=energy | 42 | 0.04540 | 0.04409 | 4.783 |

Paired analysis status is exploratory cluster bootstrap. See statistics.json for contrasts.
Only aggregate results are included. Per-window predictions and training diagnostics stay local.
