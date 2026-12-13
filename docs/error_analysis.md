# Error analysis

The seed-42 B10 pilot missed 103 of 115 short-listener positives at 0 dB. Its 202 false shifts include three cases of overlap without a reference shift. In 23 windows it missed at least one focal positive while selecting no frame from the last 200 ms. None of those associations establishes that a different gate would have corrected the error. The validation thresholds were estimated on clean speech.

The final four observed frames had mean B10 update rates of 55.5% before hold-positive horizons, 49.5% for shift, 35.0% for overlap and 37.2% for short listener speech at 0 dB. Corresponding standard B7 rates were 69.7%, 62.1%, 31.2% and 38.0%. The complete-window budget stays at 35% for both. A positive horizon can begin up to 500 ms before the event, so these are cut-relative summaries.

The locally generated gate plot aligns neighboring forecast cuts around the first positive target pair in the seed-42 evaluation order. Crosses mark positive forecast intervals. A low score at a reference onset can reflect weak ranking, a duration ambiguity, cross-talk or an upstream cue error. Review before inferring intent.

The generated errors.csv records matching windows for each rule. The internal runs/PROFILE/review_errors.csv stores anonymous recording indices, frame offsets, reference indicators and probabilities for the first three matches per category. A disagreement means at least one label favored the comparator, even when its other labels were wrong. No recordings or identifiable feature traces enter the figure. Error counts are descriptive and were never used to tune the trained models.
