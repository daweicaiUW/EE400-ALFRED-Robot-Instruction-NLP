# Verification record

## Evidence checked

All three source notebooks are preserved byte-for-byte. They originally had no saved cell outputs. CPU reruns on Python 3.12.14 used NumPy 2.2.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.7.2 and Gensim 4.4.0.

The fixed text checksum matched every input. All 1,000 k-means assignments matched the archived CSV. LDA and NMF reproduced all 13 topic counts and top-ten term lists. The selected coherence values reproduced to the stated precision.

The author reran Week 9 in Colab. Each maximum score, primary label and threshold count was checked against the full seven-score row. Topic summary counts matched the individual assignments. Raw and thresholded predictions agree because every winning score exceeds 0.5.

The original ALFRED training JSONs were later recovered. Each of 1,000 instructions matched the original text, annotation index, step index and task identifiers. The expert evaluator then applied the documented mapping. Separate scikit-learn calculations reproduced accuracy and macro-F1 to numerical precision.

## Historical BERTopic change

| Version | Full topics | Filtered topics | Full outliers | Filtered outliers |
|---|---:|---:|---:|---:|
| Earlier presentation | 28 | 18 | 139 | 159 |
| Verified Colab rerun | 27 | 22 | 109 | 212 |

The current report uses the rerun. The original environment and model revisions are unknown, so the difference has no verified cause. Zero-shot category totals and the 668 paired matches agree with the presentation.

## Interpretation limits

The expert comparison maps 959 rows to five supported reference classes. It evaluates primary subgoals and excludes 41 heating/cooling steps. No independent seven-category human test was completed. The blank 50-row audit sheet was not treated as ground truth.

A zero feature row at sample 930 receives tied topic assignments in the classical models. Reported NMF coherence filters bigrams from the top-term lists. Several zero-shot labels can receive high scores simultaneously.

## Package validation

verify_results.py checks score bounds, maxima, threshold counts, ID alignment, reference mapping, external metrics, BERTopic counts and file checksums. It supports offline inspection of stored evidence. evaluate_expert_labels.py validates labels against original JSONs when available. Restoring the source sample uses per-row hashes and an ordered corpus checksum.

The package includes no fabricated repository URL, model accuracy or human annotation.


The publication package was checked with verify_results.py. restore_sample.py reconstructed the complete sample from the original training JSONs with the exact expected checksum. prepare_notebooks.py successfully created a shared run directory from that restored CSV. All eight Python scripts parsed and the three notebooks matched the source files byte-for-byte. No neural model retraining was required for packaging.
