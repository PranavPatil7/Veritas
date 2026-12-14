import numpy as np

from guardian_of_truth.cache import FeatureCache
from guardian_of_truth.config import DetectorConfig
from guardian_of_truth.detector import ContrastiveProbeDetector


def config() -> DetectorConfig:
    source = {
        f"L{layer}{suffix}": ("training" if layer == 3 else "synthetic")
        for layer in (3, 9, 15)
        for suffix in ("", "_mean")
    }
    return DetectorConfig.from_dict(
        {
            "schema_version": 1,
            "model_id": "test/model",
            "probe_layers": [3, 9, 15],
            "n_uncertainty_scalars": 18,
            "pca_first_token": 4,
            "pca_mean_token": 3,
            "logistic_regression_C": 0.1,
            "class_weight": None,
            "synthetic_weight": 1,
            "add_hidden_state_norms": True,
            "direction_source": source,
            "expected_feature_dimension": 51,
            "reported_public_pr_auc": None,
            "random_state": 42,
        }
    )


def make_cache(seed: int, rows: int = 40) -> FeatureCache:
    rng = np.random.default_rng(seed)
    labels = np.arange(rows) % 2
    signal = labels[:, None] * 0.8
    arrays = {"scalars": rng.normal(size=(rows, 18)).astype(np.float32)}
    arrays["scalars"][:, 0] += labels
    for layer in (3, 9, 15):
        arrays[f"L{layer}"] = (rng.normal(size=(rows, 10)) + signal).astype(np.float32)
        arrays[f"L{layer}_mean"] = (rng.normal(size=(rows, 10)) + signal).astype(np.float32)
    arrays["labels"] = labels.astype(np.int64)
    arrays["row_indices"] = np.arange(rows)
    return FeatureCache(arrays)


def test_fit_save_load_and_predict(tmp_path):
    detector = ContrastiveProbeDetector(config()).fit(make_cache(1), make_cache(2))
    evaluation = make_cache(3)
    probabilities = detector.predict_proba(evaluation)
    assert probabilities.shape == (40,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    artifact = tmp_path / "detector.joblib"
    detector.save(artifact)
    restored = ContrastiveProbeDetector.load(artifact)
    assert np.allclose(restored.predict_proba(evaluation), probabilities)
