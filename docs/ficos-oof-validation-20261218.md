# FiCoS: five-fold candidate cross-fitting and selector ablation

## Protocol

- Five chronological Mask R-CNN detector folds completed 24 epochs each (run 8083). The fold exports cover 622 distinct training images, each predicted once by a detector that did not use it for training or checkpoint selection. The split used a temporal gap of over three days. The exports yielded 17,248 out-of-fold (OOF) mask candidates for selector refitting.
- The selectors were compared on the same 144-image outer validation set for detector seed 3020, using the same validation candidate bank and a sweep of 126 configurations per selector. Head refits and evaluation are recorded in runs 8139 and 8140. The confidence baseline requires no learned head but uses the same tuning budget.
- The score-only control keeps the MLP architecture and masks all but the two score features. It uses the same OOF candidate training set and validation protocol as the full MLP.

## Results

| Selector | Validation PQ (seed 3020) |
| --- | ---: |
| Detector confidence | 0.4242 |
| L2 logistic regression, OOF | 0.4224 |
| MLP, score-only, OOF | 0.4223 |
| MLP, full features, OOF | 0.4300 |

The full MLP scored 0.0077 PQ higher than the score-only MLP and 0.0058 higher than detector confidence in this validation comparison. These are descriptive, single-seed validation results. The five folds generated training proposals; the table does not report a five-fold test mean, a new test evaluation, or a statistically established test-set advantage. The earlier matched-budget replay on 192 test images used in-sample detector candidates for head fitting and is a separate experiment. Do not pool or directly compare the reported test and validation PQ values.

This note records aggregate results and run provenance only. It does not change the model or evaluator and does not include training images, checkpoints, or per-image predictions.
