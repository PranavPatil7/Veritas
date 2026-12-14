from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

QUESTION_COLUMNS = ("prompt", "question")
ANSWER_COLUMNS = ("model_answer", "response", "answer")
LABEL_COLUMNS = ("is_hallucination", "label")


@dataclass(frozen=True)
class DatasetSummary:
    path: str
    rows: int
    labeled_rows: int
    hallucinations: int | None
    hallucination_rate: float | None
    question_column: str
    answer_column: str
    label_column: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def first_existing(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    available = set(columns)
    return next((name for name in candidates if name in available), None)


def infer_columns(frame: pd.DataFrame, require_labels: bool = False) -> tuple[str, str, str | None]:
    question = first_existing(frame.columns, QUESTION_COLUMNS)
    answer = first_existing(frame.columns, ANSWER_COLUMNS)
    label = first_existing(frame.columns, LABEL_COLUMNS)
    if question is None:
        raise ValueError(f"No question column found; expected one of {QUESTION_COLUMNS}")
    if answer is None:
        raise ValueError(f"No answer column found; expected one of {ANSWER_COLUMNS}")
    if require_labels and label is None:
        raise ValueError(f"No label column found; expected one of {LABEL_COLUMNS}")
    return question, answer, label


def load_dataset(path: str | Path, require_labels: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(path)
    question, answer, label = infer_columns(frame, require_labels=require_labels)
    frame = frame.copy()
    frame["source_row_index"] = range(len(frame))
    valid = frame[question].notna() & frame[answer].notna()
    frame = frame.loc[valid].copy()
    frame[question] = frame[question].astype(str)
    frame[answer] = frame[answer].astype(str)
    frame = frame[~frame[answer].str.startswith("[ERROR")].reset_index(drop=True)

    if label is not None:
        labeled_rows = int(frame[label].notna().sum())
        if labeled_rows == 0 and not require_labels:
            frame = frame.drop(columns=[label])
            label = None
        elif labeled_rows != len(frame):
            raise ValueError(
                f"Partially labeled datasets are unsupported: {labeled_rows}/{len(frame)} rows labeled"
            )
        else:
            frame[label] = frame[label].astype(int)
            invalid = set(frame[label].unique()) - {0, 1}
            if invalid:
                raise ValueError(f"Labels must be binary; found {sorted(invalid)}")
    elif require_labels:
        raise ValueError(f"No label column found; expected one of {LABEL_COLUMNS}")
    return frame


def summarize_dataset(path: str | Path) -> DatasetSummary:
    frame = pd.read_csv(path)
    question, answer, label = infer_columns(frame, require_labels=False)
    labeled_rows = int(frame[label].notna().sum()) if label else 0
    hallucinations = int(frame.loc[frame[label].notna(), label].astype(int).sum()) if label else None
    rate = hallucinations / labeled_rows if label and labeled_rows else None
    return DatasetSummary(
        path=str(path),
        rows=len(frame),
        labeled_rows=labeled_rows,
        hallucinations=hallucinations,
        hallucination_rate=rate,
        question_column=question,
        answer_column=answer,
        label_column=label,
    )
