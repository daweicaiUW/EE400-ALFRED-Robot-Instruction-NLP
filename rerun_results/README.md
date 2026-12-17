# Verified Colab results

These files originate from the author-provided EE400_Week9_Rerun_Results exports. The two score CSVs are copied byte-for-byte. assignments.csv retains sample identifiers, topic IDs, primary predictions, maximum scores and above-threshold candidate counts. It omits raw source text. Join it to 00_ALFRED_Sample/manifest.csv by sample_id. Score rows correspond to this order.

All 1,000 texts and identifiers were checked against the original sample before preparing this package. Both sets have no uncertain winners at 0.5. Seven-category totals match the earlier slides and paired agreement is 668/1000. BERTopic now has 27/22 non-outlier topics and 109/212 outliers. The earlier slides recorded 28/18 topics and 139/159 outliers. No environment capture was provided, so the cause of the change remains unverified. No completed human labels are available.

Run plot_transitions.py for the paired transitions, and paper_assets.py for the paper summary tables after generating the classical outputs. Full source file hashes and checks are in the report verification log.
