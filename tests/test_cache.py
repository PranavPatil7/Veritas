import numpy as np

from guardian_of_truth.cache import FeatureCache, merge_caches


def make_cache(rows: int) -> FeatureCache:
    rng = np.random.default_rng(rows)
    arrays = {"scalars": rng.normal(size=(rows, 18)).astype(np.float32)}
    for layer in (3, 9, 15):
        arrays[f"L{layer}"] = rng.normal(size=(rows, 12)).astype(np.float32)
        arrays[f"L{layer}_mean"] = rng.normal(size=(rows, 12)).astype(np.float32)
    arrays["labels"] = np.arange(rows) % 2
    arrays["row_indices"] = np.arange(rows)
    return FeatureCache(arrays)


def test_merge_caches_concatenates_rows():
    merged = merge_caches([make_cache(4), make_cache(6)])
    assert merged.size == 10
    merged.validate((3, 9, 15), require_labels=True)


def test_merge_rejects_mismatched_keys():
    first = FeatureCache(
        {
            "scalars": np.zeros((2, 18), dtype=np.float32),
            "L3": np.zeros((2, 4), dtype=np.float32),
            "L3_mean": np.zeros((2, 4), dtype=np.float32),
            "labels": np.array([0, 1]),
        }
    )
    second = FeatureCache(
        {
            "scalars": np.zeros((2, 18), dtype=np.float32),
            "L3": np.zeros((2, 4), dtype=np.float32),
            "L3_mean": np.zeros((2, 4), dtype=np.float32),
        }
    )
    with np.testing.assert_raises(ValueError):
        merge_caches([first, second])


def test_non_binary_float_labels_are_rejected():
    cache = FeatureCache(
        {
            "scalars": np.zeros((2, 18), dtype=np.float32),
            "L3": np.zeros((2, 4), dtype=np.float32),
            "L3_mean": np.zeros((2, 4), dtype=np.float32),
            "labels": np.array([0.0, 0.5]),
        }
    )
    with np.testing.assert_raises(ValueError):
        cache.validate([3], require_labels=True)
