# Data

The repository includes three labeled training splits and the public benchmark that were present in the project archive.

## Included files

| File | Role | Rows |
|---|---|---:|
| `training_data_labeled.csv` | Base judge-labeled corpus | 4,001 |
| `training_data_labeled_hot.csv` | Higher-temperature generation split | 3,318 |
| `training_data_labeled_subtle.csv` | Smaller subtle-error split | 327 |
| `knowledge_bench_public.csv` | Public development benchmark | 1,044 |

The question pool was assembled from translated factual QA material and additional generated question sets; GigaChat produced model answers and a stronger offline judge supplied labels. The exact synthetic corpus used in the final contrast-direction stage is not included.

## Schemas

Training files:

```text
prompt, model_answer, gold_answer, source, is_hallucination, explanation
```

Public benchmark:

```text
prompt, model_answer, is_hallucination, correct_answer, comment
```

## Licensing and privacy

The MIT license in the repository applies to original code and documentation, not automatically to upstream datasets or model outputs. Before redistributing or reusing the CSV files outside research review, verify the terms of the underlying sources. No private benchmark data or credentials are included.

Run `guardian-truth inspect-data` to validate counts and label rates.
