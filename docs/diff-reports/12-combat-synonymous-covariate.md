# ComBat: `is_synonymous` covariate instead of the variant

**Commit:** ComBat (`fisseq_common.combat.combat_frame`, so COMBAT_FEATURES, COMBAT_OVWT and
fisseqborn's `Profiles.combat` / `OvwtScores.combat`) now uses one binary covariate,
`is_synonymous`, instead of the variant label. A variant measured in only one experiment is no
longer dropped.

**Why.** With the variant as a covariate, every variant has its own effect in the model. A
variant seen in a single experiment then can't be told apart from that experiment's batch
effect, so it had to be dropped. With `is_synonymous`, batch effects are estimated from all
rows, and only the synonymous/non-synonymous difference is protected. The design matrix also
shrinks from one column per variant (~1,900 on a full run) to one.

## Code changes

1. `combat_frame` builds the covariate from
   `variant_type_expr(label_column) == "Synonymous"`. Tagged pseudo-variants (`A12A:<tag>`)
   count as synonymous; WT, null labels and every other type don't. If every row falls on one
   side, the covariate is left out with a warning and only the batch is modelled.
2. `drop_single_batch_variants` and its call are removed. The null handling is now two steps:
   all-null rows, then columns still holding a null.

## Output change

| File | Change |
|---|---|
| `combat/features.parquet`, `combat_cp_features/features.parquet` | every corrected value changes (same rows, columns and order); median relative change ~9% (`combat`) and ~18% (`combat_cp_features`) |
| `combat/ovwt_scores.parquet`, `combat_cp_features/ovwt_scores.parquet` | identical: the fixture's corrected AUROCs are NaN both before and after |

The `embeddings_two` fixture has three variants (`A1A`, `A2A` synonymous; `M1K` missense) in
both experiments, so no variant was dropped before, and the row counts don't change. On real
runs, variants measured in a single experiment now appear in the ComBat outputs.
