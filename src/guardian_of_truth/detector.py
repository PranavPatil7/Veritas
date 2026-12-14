from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from guardian_of_truth.cache import FeatureCache
from guardian_of_truth.config import DetectorConfig
from guardian_of_truth.uncertainty import UNCERTAINTY_FEATURE_NAMES


def _canonical_source(value: str) -> str:
    return {"old": "training", "gen": "synthetic"}.get(value, value)


@dataclass
class ContrastiveProbeDetector:
    config: DetectorConfig
    scaler: StandardScaler | None = None
    classifier: LogisticRegression | None = None
    pcas: dict[str, PCA] | None = None
    directions: dict[str, np.ndarray] | None = None
    feature_names: list[str] | None = None

    def _probe_keys(self) -> list[str]:
        return [
            f"L{layer}{suffix}"
            for layer in self.config.probe_layers
            for suffix in ("", "_mean")
        ]

    @staticmethod
    def _direction(matrix: np.ndarray, labels: np.ndarray) -> np.ndarray:
        positives = matrix[labels == 1]
        negatives = matrix[labels == 0]
        if len(positives) == 0 or len(negatives) == 0:
            raise ValueError("Contrast direction requires both label classes")
        direction = positives.mean(axis=0) - negatives.mean(axis=0)
        norm = np.linalg.norm(direction)
        if norm <= 1e-12:
            raise ValueError("Contrast direction has near-zero norm")
        return direction / norm

    def fit(self, training: FeatureCache, synthetic: FeatureCache | None = None) -> "ContrastiveProbeDetector":
        training.validate(
            self.config.probe_layers,
            self.config.n_uncertainty_scalars,
            require_labels=True,
        )
        needs_synthetic = self.config.synthetic_weight > 0 or any(
            _canonical_source(source) == "synthetic"
            for source in self.config.direction_source.values()
        )
        if needs_synthetic:
            if synthetic is None:
                raise ValueError("Configuration requires a labeled synthetic feature cache")
            synthetic.validate(
                self.config.probe_layers,
                self.config.n_uncertainty_scalars,
                require_labels=True,
            )

        y_training = training.labels
        assert y_training is not None
        y_parts = [y_training]
        cache_parts = [training]
        if synthetic is not None and self.config.synthetic_weight > 0:
            y_synthetic = synthetic.labels
            assert y_synthetic is not None
            for _ in range(self.config.synthetic_weight):
                y_parts.append(y_synthetic)
                cache_parts.append(synthetic)
        labels = np.concatenate(y_parts)

        matrix_parts: list[np.ndarray] = [
            np.concatenate(
                [cache.arrays["scalars"][:, : self.config.n_uncertainty_scalars] for cache in cache_parts],
                axis=0,
            )
        ]
        feature_names = list(UNCERTAINTY_FEATURE_NAMES)
        self.pcas = {}
        self.directions = {}

        for key in self._probe_keys():
            raw = np.concatenate([cache.arrays[key] for cache in cache_parts], axis=0)
            requested = self.config.pca_mean_token if key.endswith("_mean") else self.config.pca_first_token
            components = min(requested, raw.shape[0] - 1, raw.shape[1])
            if components <= 0:
                raise ValueError(f"Not enough rows to fit PCA for {key}")
            pca = PCA(n_components=components, random_state=self.config.random_state)
            projected = pca.fit_transform(raw)
            self.pcas[key] = pca
            matrix_parts.append(projected)
            feature_names.extend(f"{key}_pca_{index:02d}" for index in range(components))

            source = _canonical_source(self.config.direction_source[key])
            if source == "training":
                source_cache = training
            elif source == "synthetic":
                if synthetic is None:
                    raise ValueError(f"{key} direction requires a synthetic cache")
                source_cache = synthetic
            else:
                raise ValueError(f"Unsupported direction source {source!r}")
            source_labels = source_cache.labels
            assert source_labels is not None
            direction = self._direction(source_cache.arrays[key], source_labels)
            self.directions[key] = direction
            matrix_parts.append((raw @ direction).reshape(-1, 1))
            feature_names.append(f"{key}_contrast_projection")

            if self.config.add_hidden_state_norms:
                matrix_parts.append(np.linalg.norm(raw, axis=1, keepdims=True))
                feature_names.append(f"{key}_l2_norm")

        matrix = np.hstack(matrix_parts)
        if matrix.shape[1] != self.config.expected_feature_dimension:
            raise RuntimeError(
                f"Feature matrix has {matrix.shape[1]} columns, expected {self.config.expected_feature_dimension}"
            )

        self.scaler = StandardScaler().fit(matrix)
        scaled = self.scaler.transform(matrix)
        self.classifier = LogisticRegression(
            C=self.config.logistic_regression_C,
            max_iter=5000,
            class_weight=self.config.class_weight,
            random_state=self.config.random_state,
        ).fit(scaled, labels)
        self.feature_names = feature_names
        return self

    def _require_fitted(self) -> None:
        if self.scaler is None or self.classifier is None or self.pcas is None or self.directions is None:
            raise RuntimeError("Detector has not been fitted")

    def transform_cache(self, cache: FeatureCache) -> np.ndarray:
        self._require_fitted()
        cache.validate(self.config.probe_layers, self.config.n_uncertainty_scalars)
        assert self.pcas is not None and self.directions is not None
        parts = [cache.arrays["scalars"][:, : self.config.n_uncertainty_scalars]]
        for key in self._probe_keys():
            raw = cache.arrays[key]
            parts.append(self.pcas[key].transform(raw))
            parts.append((raw @ self.directions[key]).reshape(-1, 1))
            if self.config.add_hidden_state_norms:
                parts.append(np.linalg.norm(raw, axis=1, keepdims=True))
        matrix = np.hstack(parts)
        if matrix.shape[1] != self.config.expected_feature_dimension:
            raise RuntimeError("Transformed feature dimension does not match configuration")
        return matrix

    def predict_proba(self, cache: FeatureCache) -> np.ndarray:
        self._require_fitted()
        assert self.scaler is not None and self.classifier is not None
        matrix = self.transform_cache(cache)
        return self.classifier.predict_proba(self.scaler.transform(matrix))[:, 1]

    def evaluate(self, cache: FeatureCache) -> float:
        cache.validate(self.config.probe_layers, self.config.n_uncertainty_scalars, require_labels=True)
        labels = cache.labels
        assert labels is not None
        return float(average_precision_score(labels, self.predict_proba(cache)))

    def save(self, path: str | Path) -> None:
        self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle: dict[str, Any] = {
            "artifact_version": 1,
            "config": self.config.to_dict(),
            "scaler": self.scaler,
            "classifier": self.classifier,
            "pcas": self.pcas,
            "directions": self.directions,
            "feature_names": self.feature_names,
        }
        joblib.dump(bundle, path)

    @classmethod
    def load(cls, path: str | Path) -> "ContrastiveProbeDetector":
        bundle = joblib.load(path)
        if bundle.get("artifact_version") != 1:
            raise ValueError("Unsupported detector artifact version")
        return cls(
            config=DetectorConfig.from_dict(bundle["config"]),
            scaler=bundle["scaler"],
            classifier=bundle["classifier"],
            pcas=bundle["pcas"],
            directions=bundle["directions"],
            feature_names=bundle["feature_names"],
        )
