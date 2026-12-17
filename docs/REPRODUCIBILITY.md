# Reproduction guide

Run commands from the repository root unless a different directory is stated. Python 3.12 was used for the classical verification.

## Install dependencies

requirements.txt includes the classical packages and notebook tools. requirements-neural.txt adds the Week 9 libraries. Core numerical versions are pinned to the verified CPU environment. Neural dependencies and model revisions were not captured from Colab, so the neural requirements are an installation specification rather than an exact lockfile.

The source notebooks use random seed 42. The dataset manifest preserves the original row order even if filesystem traversal order differs.

## Obtain the input

Place the existing ALFRED_1000_step_instructions.csv in the repository root. Alternatively, download the original training trajectory JSONs from ALFRED and run restore_sample.py with the directory immediately above the task-type folders.

The restore script verifies each text hash and the complete ordered checksum. It refuses to overwrite an existing CSV. No resampling is needed.

prepare_notebooks.py copies the sample and the unchanged three notebooks into a fresh common folder, along with supplement.py and audit_scores.py. It refuses to overwrite existing run files. Jupyter kernels started from those copied notebooks see the same CSV.

## Notebook sequence

| Notebook | Main settings | Outputs |
|---|---|---|
| k-means | TF-IDF, 1–2 grams, min_df 3, max_df 0.8, 1,300-feature cap, 708 fitted features; k 2–12; 15 initializations; 300 iterations | alfred_kmeans_final_results/ with assignments, selection scores, cluster summaries, stability and plots |
| LDA/NMF | Same vectorizer rules; batch LDA on counts, 30 iterations; NMF on TF-IDF, NNDSVDa, 450 iterations; k 2–8 | alfred_milestone4_results/ with selection metrics, topic terms, dominant assignments and plots |
| BERTopic/BART | MiniLM-L6-v2; UMAP 15 neighbors, 5 components, cosine, min_dist 0; HDBSCAN min_cluster_size 15, min_samples 5; BART-large-MNLI, batch size 16 | Topic summaries, preprocessing, paired predictions, score matrices and a blank audit form |

For LDA/NMF, retain SOURCE = "CSV". The notebook’s unused historical filesystem path applies only to the alternate extraction mode. The final cell explicitly selects LDA k=6 and NMF k=7. Check those choices against the exported sweep.

In the LDA/NMF notebook, execute the following extra cell after the experiment to save leading-term weights and coherence inclusion flags.

    %run -i supplement.py

In the Week 9 notebook, the original-cluster keyword update changes representations without changing membership. The separate action-view fit recomputes embeddings and clusters. Retain preprocessing_examples.csv, both topic summaries, week9_predictions.csv, zero_scores_full.csv and zero_scores_action.csv. The original notebook does not save model revisions.

From the run directory, check newly generated scores with the following command.

    python audit_scores.py

It writes transition_raw.csv and transition_filtered.csv and checks thresholded predictions. Keep a new run separate if its results differ.

## Google Colab

Upload a source notebook and the shared CSV to a Colab session. Keep the CSV under its exact filename in /content. For the classical notebooks, upload requirements.txt and install with %pip install -r requirements.txt. The Week 9 notebook has its own dependency cell. A GPU speeds up BART inference. Restart the kernel if an installation changes imported packages, then rerun cells from the beginning.

Run every code cell in order. Save outputs before resetting or closing the session. If the notebooks run in separate sessions, gather the two classical result folders and the same CSV into one local run folder for figure generation.

The notebook fallback upload prompts require the CSV to be uploaded again in a new session. No previous runtime storage is assumed.

## Expected checks

- Sample contains 1,000 normalized unique instructions from 918 trajectories.
- Classical feature matrix is 1,000 by 708.
- k-means has sizes 432, 396 and 172 at k=3.
- LDA coherence peaks at k=6 and NMF at k=7.
- The action view has 977 distinct strings among 1,000 paired rows.
- The saved neural rerun has BERTopic counts 27/22 and outliers 109/212.
- Both saved score matrices have 1,000 rows and seven columns.
- Agreement is 668/1,000. No primary label falls below 0.5.
- External expert mapping covers 959 rows with 587/606 correct predictions.

Some model outputs can differ across dependency versions. Export the environment with python -m pip freeze and record the downloaded model revisions with future runs.

## Generate report assets

| Command or script | Output |
|---|---|
| paper_assets.py run paper | Figs. 1–3, Tables I–II, corpus statistics and classical comparisons |
| plot_transitions.py paper | Fig. 4 and the 7-by-7 transition table |
| evaluate_expert_labels.py | Source-aligned references, external metrics and confusion matrices |
| supplement.py in Notebook 2 | Top-term weights with coherence inclusion flags |

The first two scripts read neural exports from rerun_results/. They reproduce the supplied report evidence, even if a new notebook run differs. Preserve the original exports and explicitly update provenance before replacing them.

Table III is a presentation of accuracy and macro-F1 from the evaluator. Its saved version is in results/table_III.csv. The paper source DOCX/PDF is maintained separately from this code package.

Pillow figures use Arial on Windows or DejaVu Sans elsewhere. PAPER_FONT and PAPER_BOLD can point to compatible TrueType font files. The Matplotlib transition plot uses DejaVu Sans.

