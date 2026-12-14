# Feature caches

Large hidden-state caches are intentionally not committed.

## Required keys

A cache produced by `guardian-truth extract` contains:

```text
scalars      float32 [N, 18]
L3           float32 [N, hidden_size]
L3_mean      float32 [N, hidden_size]
L9           float32 [N, hidden_size]
L9_mean      float32 [N, hidden_size]
L15          float32 [N, hidden_size]
L15_mean     float32 [N, hidden_size]
row_indices  int64   [N]
labels       int64   [N]       # present for labeled CSVs
metadata_json scalar string
```

## Recommended filenames

```text
features/training_base.npz
features/training_hot.npz
features/training_subtle.npz
features/training.npz          # merged training cache
features/synthetic.npz         # not included
features/public.npz
```

Use `guardian-truth merge-caches` to combine compatible caches. The command validates keys and hidden dimensions before concatenation.
