# Experiment registry

| Question | Contrast and outcome | Figures | Tables |
|---|---|---|---|
| RQ1 | B2/B3 vs B6/B7, AP, MACs, update rate and latency | 4,7,8 | 2,7 |
| **RQ2** | B7 minus B3, paired AP loss contrast across targets and budget | 3,5,7 | 3,5,8 |
| **RQ3** | B10 minus B7 plus periodic, random, energy and auxiliary controls at equal K | 5,7,9 | 3,5,8 |
| RQ4 | Audio, visual, both, missing-feature interventions, mono and separate reference arms | 4,11 | 4,5 |
| RQ5 | B7, duplication, weighting, focal, B8 and B9, fixed/learned variance | 5,6 | 5,6 |
| RQ6 | Five embedding privacy budgets, AP, diversity, MMD and fitting cost | 6,8 | 6,7 |
| RQ7 | Group splits, domain shift and withheld noise categories | 11,12 | 4,9 |

1. Legacy diagnostic is frozen. Reproduction is separate. Original label-template results do not establish anticipation.
2. Development covers engineering checks and exploratory ranking on two local evaluation groups. Initial prefix-calibrated trials are invalid for SNR claims and excluded by source version. Changed code now invalidates running workers. The corrected suite reran from a fresh process.
3. The train-pool pilot uses fresh evaluation identities, two epochs and two seeds for B3/B7/B10. Small-sample inference remains exploratory. Baseline support runs use seed 42. See generated reports for completed rows.
4. Main and extended are plans. Reserve official test until after independent label review and tuning. Run all five seeds with the same optimization protocol. The CLI's local test label always refers to a local manifest partition. Never reinterpret it as an official score.
5. Table 9 identifies the observed evaluation design. The locally generated Figure 12 shows per-group AP on unseen participant codes. A cross-domain contrast requires separate data. After review, use python -m scripts.transfer RUN_DIRECTORY --target MANIFEST_NAME to apply frozen statistics and thresholds to compatible disjoint records. Use --known only on a same-source target containing additional interactions from previously observed participants.
