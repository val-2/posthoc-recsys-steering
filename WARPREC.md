# Fixes to WarpRec in the fork

The thesis uses a fork of WarpRec, [val-2/warprec](https://github.com/val-2/warprec). The fork fixes the bugs listed below, which came up during the thesis work and are still present in WarpRec `main` at commit `16a22a07`.

The fixes solved the problems met in the thesis, but they have not been checked for regressions in the parts of WarpRec that the thesis does not use.

The fork commits apply in order on WarpRec `main` without conflicts. Some build on earlier fork commits, so a single commit taken alone may not apply.

## Bugs in the regular training and evaluation pipeline

### ARP gives popularity 1 to items never seen in training

Fixed in [`6c83a637`](https://github.com/val-2/warprec/commit/6c83a63711d45ee75554d622100891cb714d02fc). `compute_popularity` clamps the training counts to a minimum of 1 (`base_metric.py:163`), so an item with no training interactions counts as popularity 1. With the `item_cold_start` split and `evaluation.candidates: cold`, a list of cold items only has ARP 1.0 instead of 0.0. ARP never divides by the popularity, so the minimum protects against nothing there.

### UserCoverageAtN ignores items with a score less than or equal to zero

Fixed in [`5b850fdc`](https://github.com/val-2/warprec/commit/5b850fdcc85c3696b88560cde43f02cf9c7f9ac5). The metric counts an item as retrieved only if its score is greater than 0 (`user_coverage_at_n.py:39`). Dot-product models often give negative scores, so a user with a full top-N list can turn out not covered. Subtracting a constant from all scores leaves the rankings unchanged, while the covered users can drop to zero. The fix counts every finite score. If `> 0` was meant to exclude the zero-score fillers of sparse models such as ItemKNN, the fix changes that behaviour.

### Masked items count in the ranking metrics

Fixed in [`aa43b24a`](https://github.com/val-2/warprec/commit/aa43b24ad828036e2c89f36cf64f2f79ebc124ea). When a user has fewer than k rankable items, the top-k holds `-inf` positions that point to masked items. This happens with the masking of already seen items, when the catalogue is small or k is large. It also happens with `evaluation.candidates: cold` when there are fewer than k candidates. The same occurs in sampled evaluation. In full evaluation the evaluator still reads relevance and popularity at those positions, so masked items can count as hits and as exposure. In sampled evaluation the padding has zero relevance. If it enters the top-k, ARP and ItemCoverage raise an error. The fix touches 23 files and makes some choices that the WarpRec maintainers may want to revisit. For example, Precision keeps the nominal k, while ARP and APLT divide by the effective list length. The recommendation writer still writes the masked items, so the written lists differ from the evaluated ones.

### A cutoff wider than the score matrix makes the evaluation fail

Fixed in [`173168e6`](https://github.com/val-2/warprec/commit/173168e6bab120c271a523ce09e98c7700d0612f), which requires `aa43b24a`. A `top_k` larger than the catalogue, or larger than the positives of a batch plus `num_negatives` in sampled evaluation, can raise a `RuntimeError` in `top_k_breaking_ties`. This happens without a generator or with tied scores. With the generator and all-distinct scores, the function instead returns a list shorter than the cutoff. The fix limits k to the width of the score matrix. A problem remains in the writer, which builds the user labels with the configured k (`base_writer.py:283`). With a list shorter than the cutoff it silently writes misaligned rows, in which a user receives the items of the next one. This also happens in WarpRec `main`. The writer needs `expand(-1, top_k_items.size(1))`.

### Training hangs when a user has no negatives left

Fixed in [`83681801`](https://github.com/val-2/warprec/commit/83681801f1302696aeac7485c2de312efbb4f2b2). `NegativeSampler` samples by rejection without checking that an unseen item exists. If the training row of a user covers all the drawable items, the DataLoader loops forever without an error. The drawable items are the whole catalogue with `negative_sampling: uniform`, or the items with non-zero training popularity with `popularity` and `neg_alpha` greater than 0. The fix raises a `DataError`. It does not cover `sample_many`, which WarpRec added in `fefcad50` for `neg_samples > 1` and which has the same loop. The sequential datasets in `session_structures.py` have the same loop too.

### `precision: 64-true` makes the graph models fail

Fixed in [`3659faba`](https://github.com/val-2/warprec/commit/3659faba2b90bca754ffd32c467667781e4c82f1). The embeddings become float64 while `SparseAdjacency` keeps the edge values in float32, so many graph models, LightGCN among them, fail at the first training step. The fix casts the edge values to the embedding dtype inside `SparseAdjacency.matmul`. DGCF, EGCF and PAAC still fail because of other dtype mismatches.

### SASRec's cross-entropy includes the padding row

Fixed in [`2653c2e5`](https://github.com/val-2/warprec/commit/2653c2e56d972debe5bd6cfd4e9a92ec43507162). With `neg_samples: 0` SASRec computes scores over all `n_items + 1` rows of the item embedding, so the padding becomes an extra class and its row receives gradient. In full ranking, `predict` instead scores only the real items. The fix covers SASRec only, while Caser, GRU4Rec, Fossil and LightSANs share the same code.

### PopDCL reads rating values as counts

Fixed in part of [`e5d2919b`](https://github.com/val-2/warprec/commit/e5d2919b48e773d8e75682ce2040afba25d422a9). PopDCL computes the item popularity and ω⁺(u) from `interactions.get_sparse()`. With `rating_type: explicit` that matrix holds the ratings while N counts the interactions, so ω⁺ can exceed 1 and is clipped. The fix binarizes the matrix. The rest of the commit aligns PopDCL with the code published by its authors, which is a choice made for the thesis, so only the binarization is part of the bug fix.

## Bugs that appear when metrics and models are used outside the pipeline

The WarpRec pipeline avoids them. Code that uses metrics and models directly, for example in a notebook, runs into them.

### The short head depends on the device

Fixed in [`ef679c92`](https://github.com/val-2/warprec/commit/ef679c9289a915a34b788229cc6f23fe987e941c). `compute_head_tail` sorts the item counts with `torch.sort`, which does not guarantee a stable order among ties. ACLT, APLT, PopREO and PopRSP all use this function. The pipeline builds the metrics with the counts on CPU. If the metrics are built on GPU, items with the same count across the 80% threshold can end up in different groups, so the same evaluation gives different values on CPU and GPU. The fix uses a stable sort.

### Graph models

The pipeline creates a new model before loading the weights and calls `eval()` before computing scores.

- [`8799f60b`](https://github.com/val-2/warprec/commit/8799f60b102afe08611283551415ff1a2872d3ad) fixes `train()` and `eval()` of the models based on `GraphRecommenderUtils`, which return None, so `model.eval().to(device)` fails.
- [`32fe976b`](https://github.com/val-2/warprec/commit/32fe976bdb412ead385419d967b4fb7ded5693bc) fixes `load_state_dict` on a model that has already computed scores in eval mode. The embeddings propagated with the old weights stay cached, so `predict` keeps returning their scores.
- [`51e22c68`](https://github.com/val-2/warprec/commit/51e22c68f6a24c746b67c73ca6e5cf7806db343e) fixes the same cache after `.double()` or `.to(device)`, when `predict` returns float32 scores or fails because the tensors are on different devices.

## Bugs found and not fixed

LightGODE clears `_cached_inference_emb` only in `train(True)`, but Lightning returns to training mode by setting `training` directly. During a `fit` the validation scores therefore stay those of the first validation epoch while the weights keep changing. Because of this, early stopping can stop training without seeing real improvements.
