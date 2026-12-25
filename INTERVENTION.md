# Reproducing the training intervention

Run `python scripts/check_intervention.py` with Python 3 and NumPy. To read a separate archive, use `python scripts/check_intervention.py --results path/to/results`. The default results directory is relative to the script. The checker reads the following three files in `results/suite_b_vision/causal/` and writes no files.

| File | Role |
| --- | --- |
| `design.json.gz` | Ordered test units, labels and the flagged and unflagged sets for each screen |
| `unit_predictions_expanded.json.gz` | Unit probabilities for 810 observations, 15 RGB configurations, five fitting seeds and seven training arms |
| `exp10_causal_retrain_expanded.json` | Reference statistics, design digest, group membership, rankings and pairwise reversals |

Keep the original compressed design file. The digest covers the compressed bytes. If available, `tables/did_exact.tsv`, `tables/leaderboard_transitions.tsv` and `tables/leaderboard_flips.tsv` under `suite_b_vision/` are checked against the recomputed values for the expanded panel. The checker reports each absent TSV and still checks the JSON references. A mismatch exits with nonzero status. Numerical comparisons use absolute tolerance `1e-12` and zero relative tolerance.

## Figure S3 and Tables S7–S8

For each metric and fitting seed, subtract the matched-random score from the targeted-removal score, then subtract the unflagged difference from the flagged difference. BA, F1 and error rate use a probability threshold of 0.5. AUROC gives half credit for ties. Brier and error rate retain their loss orientation.

The checker draws 10,000 multinomial samples of whole units within each screen-by-label stratum. It shares each draw across arms, configurations and the five fixed fits. The NumPy generator seeds are 202612011 through 202612013 for S1 through S3. Full-test summaries use label strata and seed 202612010. Intervals are pointwise 2.5th and 97.5th percentiles of the paired estimates, conditional on the fitted models.

Group means give each configuration equal weight. The matched comparison restricts both groups to ConvNeXt-Tiny, Swin-Tiny and ViT-B/16. The reference BA contrasts in percentage points are

| Screen | FT8 − LP5 (95% interval) | Matched FT3 − LP3 (95% interval) |
| --- | ---: | ---: |
| S1 | +0.071 [−2.139, +2.063] | +1.312 [−0.343, +3.110] |
| S2 | −4.572 [−7.732, −1.592] | −1.548 [−4.217, +1.283] |
| S3 | −4.365 [−6.549, −2.195] | −0.541 [−2.373, +1.267] |

## Table S13

Rank the mean of the five seed scores on all 810 units for each arm. Lower Brier loss ranks higher. For each screen and metric, the checker compares all 105 pairs under targeted removal with both full and matched-random training. A strict reversal requires opposite signs with both gap magnitudes above `1e-12`. It verifies the pair identities, gaps, changes, intervals and seed counts.

The archived run gives 420 interaction summaries, 540 mean ranks and 344 strict reversals. For S3, the BA leader is Swin FT under full training, ConvNeXt FT under matched removal and Swin FT under targeted removal. Targeting reverses eight BA pairs relative to full training and 27 relative to matched removal.

This check reproduces the statistical analysis from frozen unit predictions. It does not refit networks or establish which physical sites recur across splits.
