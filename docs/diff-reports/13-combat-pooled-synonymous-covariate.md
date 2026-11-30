# ComBat: the variant as covariate, synonymous variants pooled

**Commit:** COMBAT_FEATURES and COMBAT_OVWT now use `pooled_synonymous` as their covariate: the
variant label, with every synonymous label (tagged or not) replaced by one `"Synonymous"`
level. Non-synonymous variants measured in only one experiment are dropped again.
`fisseq_common.combat.combat_frame` (and fisseqborn's `Profiles.combat` / `OvwtScores.combat`)
now takes the covariates as an argument. The fisseqborn methods use no covariate by default.

**Why.** This is a middle ground between the two earlier models. With the plain variant
label (before report 12), each synonymous control was its own level, so differences between
controls were protected and only the variants shared across experiments informed the batch
effect. With `is_synonymous` (report 12), only the synonymous/non-synonymous difference was
protected, so an experiment that measured a different mix of non-synonymous variants had part
of that difference corrected away. The pooled model keeps each non-synonymous variant's effect
and treats the synonymous variants as exchangeable controls. Their spread stays in the residual,
so it informs each experiment's scale.

## Code changes

1. `combat_frame(..., covariates=...)`: a column name, a polars expression or a list of them
   (`None`: batch alone). A numeric covariate is continuous. A boolean, string, categorical or
   enum covariate is categorical. A covariate left constant is dropped with a warning, and a
   null in a covariate raises. `combat()` takes a name → values mapping plus `continuous`.
2. New `pooled_synonymous(label_column)`, used by both stages. `is_synonymous` is kept for
   fisseqborn callers.
3. Rows of a categorical covariate's level that appears in only one experiment are dropped,
   with a warning naming the levels. The step runs after all-null rows are dropped and before
   holey columns are dropped. With `pooled_synonymous` this drops non-synonymous variants
   measured in a single experiment (as `drop_single_batch_variants` did before report 12).
   Synonymous variants are never dropped, because they share the pooled level.

## Output change

| File | Change |
|---|---|
| `combat/*.parquet`, `combat_cp_features/*.parquet` | identical |

The `embeddings_two` fixture has two synonymous variants (`A1A`, `A2A`) and one missense
variant (`M1K`), all measured in both experiments. The pooled covariate's levels are
`Synonymous` and `M1K`, which is the same design as `is_synonymous`, so the references don't
change. On real runs, every non-synonymous variant gets its own effect, and variants measured in
a single experiment are dropped from the ComBat outputs.
