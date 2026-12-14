from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DetectorConfig:
    schema_version: int
    model_id: str
    probe_layers: tuple[int, ...]
    n_uncertainty_scalars: int
    pca_first_token: int
    pca_mean_token: int
    logistic_regression_C: float
    class_weight: str | None
    synthetic_weight: int
    add_hidden_state_norms: bool
    direction_source: dict[str, str]
    expected_feature_dimension: int
    reported_public_pr_auc: float | None
    random_state: int = 42

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DetectorConfig":
        aliases = {
            "gen_weight": "synthetic_weight",
            "add_norms": "add_hidden_state_norms",
        }
        data = dict(raw)
        for old, new in aliases.items():
            if old in data and new not in data:
                data[new] = data.pop(old)
        if "probe_layers" in data:
            data["probe_layers"] = tuple(int(x) for x in data["probe_layers"])
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported config schema_version={self.schema_version}")
        if not self.model_id:
            raise ValueError("model_id must be non-empty")
        if not self.probe_layers or len(set(self.probe_layers)) != len(self.probe_layers):
            raise ValueError("probe_layers must be a non-empty unique sequence")
        if any(layer < 0 for layer in self.probe_layers):
            raise ValueError("probe_layers cannot contain negative indices")
        if self.n_uncertainty_scalars != 18:
            raise ValueError("This implementation defines exactly 18 uncertainty scalars")
        if self.pca_first_token <= 0 or self.pca_mean_token <= 0:
            raise ValueError("PCA dimensions must be positive")
        if self.logistic_regression_C <= 0:
            raise ValueError("logistic_regression_C must be positive")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be null or 'balanced'")
        if self.synthetic_weight < 0:
            raise ValueError("synthetic_weight cannot be negative")
        if self.reported_public_pr_auc is not None and not 0 <= self.reported_public_pr_auc <= 1:
            raise ValueError("reported_public_pr_auc must be between 0 and 1")
        allowed_sources = {"training", "synthetic", "old", "gen"}
        expected_keys = {
            f"L{layer}{suffix}"
            for layer in self.probe_layers
            for suffix in ("", "_mean")
        }
        if set(self.direction_source) != expected_keys:
            missing = sorted(expected_keys - set(self.direction_source))
            extra = sorted(set(self.direction_source) - expected_keys)
            raise ValueError(f"direction_source mismatch; missing={missing}, extra={extra}")
        invalid = {k: v for k, v in self.direction_source.items() if v not in allowed_sources}
        if invalid:
            raise ValueError(f"Invalid direction sources: {invalid}")
        calculated = self.feature_dimension()
        if calculated != self.expected_feature_dimension:
            raise ValueError(
                f"expected_feature_dimension={self.expected_feature_dimension}, calculated={calculated}"
            )

    def feature_dimension(self) -> int:
        per_layer = self.pca_first_token + 1 + self.pca_mean_token + 1
        if self.add_hidden_state_norms:
            per_layer += 2
        return self.n_uncertainty_scalars + len(self.probe_layers) * per_layer

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["probe_layers"] = list(self.probe_layers)
        return data


def load_config(path: str | Path) -> DetectorConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        return DetectorConfig.from_dict(json.load(handle))
