# From Words to Robot Actions

**Discovering Meaningful Patterns in Robot Instructions Using NLP**

Dawei Cai  
Department of Electrical & Computer Engineering, University of Washington  
EE 400 / EE 598 · daweic@uw.edu

Can NLP methods identify meaningful task and language patterns in robot instructions without training on task labels?

This project analyzes **1,000 distinct human-written ALFRED step instructions** using k-means, LDA, NMF, BERTopic, and zero-shot classification with BART-MNLI. It connects the results through action intent, object/location, and linguistic pattern. ALFRED task types and expert actions were excluded from model fitting. Expert actions were recovered afterward for evaluation.

![Analysis workflow](figures/fig1_workflow.png)

## Main results

| Method or comparison | Verified result |
|---|---|
| k-means | k = 3, cosine silhouette 0.065695 |
| LDA | 6 topics, C_v coherence 0.576295 |
| NMF | 7 topics, C_v coherence 0.719222 |
| BERTopic, full text | 27 non-outlier topics, 10.9% outliers |
| BERTopic, action-focused text | 22 non-outlier topics, 21.2% outliers |
| Zero-shot prediction agreement | 668 / 1,000 = 66.8% |
| Expert-subgoal accuracy, full text | 587 / 959 = 61.21% |
| Expert-subgoal accuracy, action-focused text | 606 / 959 = 63.19% |
| Macro-F1 over five supported reference classes | 0.3945 → 0.5081 |

Navigation is the most consistent pattern across the models. Preprocessing changes 332 zero-shot predictions. It improves mapped-subgoal accuracy by 1.98 percentage points, while increasing BERTopic outliers.

**Evaluation scope matters.** The expert comparison covers 959 steps. The remaining 41 involve heating or cooling, which the seven candidate labels do not represent. Opening/closing and inspection have no direct high-level reference class in the chosen mapping. The 66.8% figure measures prediction consistency between text views. See [evaluation definitions and limitations](docs/EVALUATION.md).

## Check the saved results

The archive includes the scores, assignment identifiers and expert-reference labels used in the final analysis. This check needs Python 3.12 and its standard library, with no model downloads.

```bash
python verify_results.py
```

Expected output includes 587 and 606 correct matches on 959 steps and a final PASS message. This checks the stored results. Regenerating model predictions requires the workflow below.

## Repository contents

| Path | Purpose |
|---|---|
| [00_ALFRED_Sample/](00_ALFRED_Sample/) | Ordered sample manifest and per-instruction text hashes |
| [01_kMeans/](01_kMeans/) | Original TF-IDF and k-means notebook |
| [02_LDA_NMF/](02_LDA_NMF/) | Original LDA/NMF notebook |
| [03_BERTopic_ZeroShot/](03_BERTopic_ZeroShot/) | Original BERTopic/BART-MNLI notebook |
| [rerun_results/](rerun_results/) | Two score matrices, prediction metadata and expert references |
| [results/](results/) | Model scans, corpus statistics, paper tables and evaluation metrics |
| [figures/](figures/) | Four paper figures |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Local and Colab execution, parameters and expected outputs |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Label mapping, metric denominators and interpretation |
| [docs/VERIFICATION.md](docs/VERIFICATION.md) | Verification status and historical result changes |
| [references.bib](references.bib) | Dataset, model and evaluation references |

## Reproduce the experiments

Start in the repository root. Use the same input CSV for all three notebooks. The sample is identified by a SHA-256 checksum of the ordered text.

```text
2b9f06c47b4906a3ab9c42285649bc9bcf71b12748e229e8c865c9e3ce5453f8
```

If the CSV is unavailable, obtain the training trajectory JSONs using the [official ALFRED dataset instructions](https://github.com/askforalfred/alfred/blob/master/data/README.md), then reconstruct the exact sample.

```bash
python restore_sample.py /path/to/json_2.1.0/train
```

Set up a Python 3.12 virtual environment. Activate it using .venv/Scripts/Activate.ps1 on Windows or source .venv/bin/activate on macOS/Linux.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python prepare_notebooks.py --sample ALFRED_1000_step_instructions.csv --out run
python -m jupyter lab run
```

Run the prepared notebooks in order from a fresh kernel for each notebook. The shared run folder contains the same CSV for every experiment.

1. EE400_ALFRED_kMeans_Colab_Final.ipynb
2. EE400_Milestone4_ALFRED_LDA_NMF_Ready.ipynb
3. EE400_Week9_BERTopic_ZeroShot.ipynb

For the third notebook, first install requirements-neural.txt. Neural inference requires pretrained model downloads. A GPU is useful for BART. The original notebook also contains its own install cell. Exact neural environment versions were not archived.

```bash
python -m pip install -r requirements-neural.txt
```

[Detailed instructions](docs/REPRODUCIBILITY.md) explain Colab, saved outputs, figure generation and the external evaluator.

## Rebuild the paper figures and tables

After both classical notebooks finish in run/, use these commands from the repository root. The neural summaries use the supplied verified rerun exports.

```bash
python paper_assets.py run paper
python plot_transitions.py paper
python evaluate_expert_labels.py --data-root /path/to/json_2.1.0/train --sample run/ALFRED_1000_step_instructions.csv --predictions run/week9_predictions.csv --out label_validation
```

The third command requires the Week 9 notebook output and original ALFRED JSONs. It checks all source texts before calculating accuracy and F1. The results already included under results/ allow inspection before running models.

## Data and attribution

The source is [ALFRED](https://askforalfred.com/), introduced by Shridhar et al. at CVPR 2020. This package includes sample identifiers, hashes, derived scores and reference labels. Raw trajectory JSONs and the complete instruction corpus are obtained separately from ALFRED. See [DATA.md](DATA.md) for provenance and [NOTICE.md](NOTICE.md) for attribution.

No completed human seven-category annotations were available. The paper uses the verified rerun and explicitly discusses the expert-label mapping limits. The original notebooks are preserved, and the supplied analysis scripts support checking the report’s figures and metrics.

