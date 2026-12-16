# Protocol specification

A plain-language restatement of Algorithm 2 (Section 6.1 of the paper).

## Writer-level unit

Every task of a writer stays in one fold. Every metric is computed on
writer-level scores, defined as the mean of the writer's ten out-of-fold
probabilities.

## Outer loop

Stratified 5-fold, repeated 10 times, so 50 outer folds. Five rather than
ten is forced by PDS-77: fifteen controls would otherwise leave one or
two per fold. The split uses `random_state = r` for repeat `r`.

## Inner loop

Stratified 5-fold on the outer-training writers, used for model
selection. The split uses `random_state = 1000 * r + f` for repeat `r`
and outer fold `f`. For every candidate configuration and every inner
fold, the scaler, the reference set, the graph, the self-supervised
encoder, the task embeddings, the detection head and every
graph-dependent quantity are refit on the inner-training writers alone,
and the inner-validation writers attach inductively exactly as test
writers do.

## Random search

Forty configurations per outer fold (seeded as `500000 + r`). The
configuration with the best mean inner-validation balanced accuracy is
selected.

## Refit and inference

Only after selection is the chosen configuration refit, Stage 1
included, on all outer-training writers. The outer-test writers are
scored once. Each test writer embeds in a separate augmented graph made
of the reference graph and that writer's own task nodes; edges between
reference and test are directed reference to test, so reference
embeddings are computed once and never receive a message from any test
writer.

## Statistics

* **Primary.** Writer-level cluster bootstrap over 10,000 draws
  (`seed=20260001`). Each draw resamples writers with replacement,
  carrying all ten repeats of a writer together. Yields the interval
  and the p-value for every difference.
* **AUROC.** DeLong test on one score per writer.
* **Complement 1.** Wilcoxon signed-rank test on the 50 paired fold
  scores under Holm correction; optimistic because folds overlap.
* **Complement 2.** Nadeau–Bengio corrected resampled t-test with
  variance term `1/50 + 1/4`; conservative because dominated by the
  five-fold train-test ratio.
* Friedman is not reported: three datasets give it almost no power.

## Determinism

Seeds are hierarchical and identical for every method
(`configs/protocol/seeds.yaml`):

```
outer_split:     r
inner_split:     1000 * r + f
model_init:      10000 * r + 100 * f + c
config_sampling: 500000 + r
bootstrap:       20260001
```

`test_seeding.py` asserts that two runs with the same schedule produce
identical predictions.
