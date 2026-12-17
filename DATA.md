# Data provenance

The corpus consists of 1,000 unique human-written step instructions from the ALFRED training split, with initial sampling seed 42. Each record identifies its trajectory file, annotation and step. These are step instructions from high_descs, with task_type retained only as metadata.

The sample manifest contains identifiers and SHA-256 text hashes. Raw instruction strings and source JSON trajectories are obtained separately from the original dataset. restore_sample.py reconstructs the exact ordered CSV.

Official dataset documentation is available at https://github.com/askforalfred/alfred/blob/master/data/README.md.

## Corpus statistics

| Measure | Words | Characters |
|---|---:|---:|
| Mean | 12.405 | 60.456 |
| Median | 11 | 55 |
| Sample standard deviation | 5.336239 | 27.220195 |
| Minimum | 2 | 15 |
| Maximum | 45 | 226 |

Word counts use whitespace splitting. Character counts include spaces and punctuation. Normalized text is lowercase with collapsed whitespace. There are 918 distinct trajectories. Filtering produces 977 unique action strings from the original 1,000 distinct instructions.

## Saved result order

Both zero_scores files follow manifest order. They have no explicit ID column. assignments.csv and expert_references.csv have sample_id, which must match the manifest row sequence. verify_results.py checks this alignment. Exact source recovery additionally requires the original JSONs.

Expert references derive from discrete_action.action in the high_pddl entry whose high_idx equals step_index. The documentation’s alignment makes this an external reference for the primary subgoal. The mapping and exclusions are in docs/EVALUATION.md.

