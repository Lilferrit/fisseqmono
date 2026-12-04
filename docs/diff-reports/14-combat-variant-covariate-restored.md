# ComBat: the variant label as the covariate again

**Commit:** reverts #31 (`is_synonymous` covariate) and #32 (`pooled_synonymous` covariate).
ComBat (`fisseq_common.combat.combat_frame`, so COMBAT_FEATURES, COMBAT_OVWT and fisseqborn's
`Profiles.combat` / `OvwtScores.combat`) again uses the variant label (`meta_aa_changes`) as a
categorical covariate, one level per variant. Variants measured in only one experiment are
dropped again (`drop_single_batch_variants`). Reports 12 and 13 went with the reverted commits.

**Why.** On real data, the raw variant label gave by far the best batch correction of the three
designs.

## Output change

| File | Change |
|---|---|
| `combat/features.parquet`, `combat_cp_features/features.parquet` | back to their values before #31 (same rows, columns and order) |
| `combat/ovwt_scores.parquet`, `combat_cp_features/ovwt_scores.parquet` | identical: the fixture's corrected AUROCs are NaN in both versions |

The `embeddings_two` fixture has its three variants in both experiments, so no rows are dropped.
On real runs, variants measured in a single experiment are no longer in the ComBat outputs.
