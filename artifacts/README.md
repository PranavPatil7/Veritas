# Trained artifacts

`guardian-truth train` writes a joblib bundle containing PCA models, contrast directions, scaler, classifier, feature names, and configuration.

Binary model artifacts are not committed because their validity depends on the exact feature caches and labels used during fitting.
