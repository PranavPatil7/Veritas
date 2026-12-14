from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class FeatureCache:
    arrays: dict[str, np.ndarray]
    path: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> "FeatureCache":
        path = Path(path)
        with np.load(path, allow_pickle=False) as source:
            arrays = {key: source[key] for key in source.files}
        return cls(arrays=arrays, path=path)

    @property
    def size(self) -> int:
        return int(self.arrays["scalars"].shape[0])

    @property
    def labels(self) -> np.ndarray | None:
        value = self.arrays.get("labels")
        if value is None:
            return None
        labels = np.asarray(value)
        if labels.ndim != 1:
            return labels
        if not np.isfinite(labels).all():
            raise ValueError("Labels contain non-finite values")
        if not np.isin(labels, [0, 1]).all():
            raise ValueError(f"Labels must be binary; found {sorted(set(labels.tolist()))}")
        return labels.astype(np.int64)

    @property
    def row_indices(self) -> np.ndarray:
        if "row_indices" in self.arrays:
            return self.arrays["row_indices"].astype(np.int64)
        if "indices" in self.arrays:
            return self.arrays["indices"].astype(np.int64)
        return np.arange(self.size, dtype=np.int64)

    def validate(
        self,
        probe_layers: Iterable[int],
        n_uncertainty: int = 18,
        require_labels: bool = False,
    ) -> None:
        required = {"scalars"}
        for layer in probe_layers:
            required.update({f"L{layer}", f"L{layer}_mean"})
        missing = sorted(required - set(self.arrays))
        if missing:
            raise ValueError(f"Feature cache is missing keys: {missing}")

        n = self.size
        scalars = self.arrays["scalars"]
        if scalars.ndim != 2 or scalars.shape[1] < n_uncertainty:
            raise ValueError(f"scalars must have at least {n_uncertainty} columns")
        if not np.isfinite(scalars[:, :n_uncertainty]).all():
            raise ValueError("scalars contains non-finite values")

        for key in required - {"scalars"}:
            value = self.arrays[key]
            if value.ndim != 2 or value.shape[0] != n:
                raise ValueError(f"{key} must be a two-dimensional array with {n} rows")
            if not np.isfinite(value).all():
                raise ValueError(f"{key} contains non-finite values")

        for index_key in ("row_indices", "indices"):
            if index_key in self.arrays and self.arrays[index_key].shape != (n,):
                raise ValueError(f"{index_key} must contain one value per row")

        if "labels" in self.arrays:
            labels = self.labels
            if labels is None or labels.shape != (n,):
                raise ValueError("labels must contain one binary value per row")
        elif require_labels:
            raise ValueError("A labeled cache must contain labels with one value per row")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.arrays)


def _canonical_arrays(cache: FeatureCache) -> dict[str, np.ndarray]:
    arrays = dict(cache.arrays)
    arrays.pop("metadata_json", None)
    if "row_indices" not in arrays and "indices" in arrays:
        arrays["row_indices"] = arrays.pop("indices")
    return arrays


def merge_caches(caches: list[FeatureCache]) -> FeatureCache:
    if not caches:
        raise ValueError("At least one cache is required")

    canonical = [_canonical_arrays(cache) for cache in caches]
    expected_keys = set(canonical[0])
    if "scalars" not in expected_keys:
        raise ValueError("Caches must contain the scalars key")

    for index, arrays in enumerate(canonical[1:], start=1):
        keys = set(arrays)
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(keys - expected_keys)
            raise ValueError(
                f"Cache {index} has incompatible keys; missing={missing}, extra={extra}"
            )

    merged: dict[str, np.ndarray] = {}
    for key in sorted(expected_keys):
        values = [arrays[key] for arrays in canonical]
        reference_shape = values[0].shape[1:]
        if any(value.shape[1:] != reference_shape for value in values):
            raise ValueError(f"Incompatible shapes for {key}: {[value.shape for value in values]}")
        merged[key] = np.concatenate(values, axis=0)

    metadata = {
        "merged_from": [str(cache.path) if cache.path else None for cache in caches],
        "rows": int(merged["scalars"].shape[0]),
    }
    merged["metadata_json"] = np.array(json.dumps(metadata, ensure_ascii=False))
    return FeatureCache(arrays=merged)
