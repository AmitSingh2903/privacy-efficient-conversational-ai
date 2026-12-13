# Seamless Interaction pilot subset

Source and terms are documented in [the access guide](data/README.md). The 94 retained naturalistic train-pool interactions provide 5.3544 conversation hours counted once per pair. The 188 vendor-scoped participant codes are unique within this subset. Identifier-level disjointness does not guarantee that no human ever appears under another identifier. Participant selection favors distinct pairs with available movement features. It can change the distribution relative to the full corpus. We have no representativeness claim.

| Local partition | Pairs | Codes | Hours | Windows | Hold | Shift | Overlap | Short listener |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 66 | 132 | 3.7861 | 26468 | 2287 | 484 | 999 | 715 |
| Validation | 14 | 28 | 0.6561 | 4556 | 340 | 84 | 104 | 91 |
| Evaluation | 14 | 28 | 0.9122 | 6400 | 534 | 93 | 177 | 115 |

Counts overlap across columns. Development is a nested 12-pair subset of pilot training. Official dev/test, improvised, CANDOR and NoXi data were not evaluated. Only anonymous aggregates are suitable for review. No recordings, raw face features or identity mappings are part of the paper.
