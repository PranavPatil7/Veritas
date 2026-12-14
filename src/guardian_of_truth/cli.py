from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from guardian_of_truth.cache import FeatureCache, merge_caches
from guardian_of_truth.config import load_config
from guardian_of_truth.data import summarize_dataset
from guardian_of_truth.detector import ContrastiveProbeDetector
from guardian_of_truth.verify import verify_repository, write_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="guardian-truth")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser("inspect-data", help="Summarize included CSV datasets")
    inspect.add_argument("--root", default=".")
    inspect.add_argument("--json", action="store_true", dest="as_json")

    verify = subparsers.add_parser("verify", help="Validate repository structure and artifacts")
    verify.add_argument("--root", default=".")
    verify.add_argument("--output")

    extract = subparsers.add_parser("extract", help="Extract hidden-state and uncertainty features")
    extract.add_argument("--config", required=True)
    extract.add_argument("--input", required=True)
    extract.add_argument("--output", required=True)

    merge = subparsers.add_parser("merge-caches", help="Merge compatible NPZ feature caches")
    merge.add_argument("--inputs", nargs="+", required=True)
    merge.add_argument("--output", required=True)

    train = subparsers.add_parser("train", help="Fit detector from cached features")
    train.add_argument("--config", required=True)
    train.add_argument("--training-cache", required=True)
    train.add_argument("--synthetic-cache")
    train.add_argument("--output", required=True)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a fitted detector on a labeled cache")
    evaluate.add_argument("--artifact", required=True)
    evaluate.add_argument("--cache", required=True)

    score = subparsers.add_parser("score", help="Score question/answer rows with a fitted detector")
    score.add_argument("--config", required=True)
    score.add_argument("--artifact", required=True)
    score.add_argument("--input", required=True)
    score.add_argument("--output", required=True)

    return parser


def _dataset_paths(root: Path) -> list[Path]:
    return [
        root / "data/training/training_data_labeled.csv",
        root / "data/training/training_data_labeled_hot.csv",
        root / "data/training/training_data_labeled_subtle.csv",
        root / "data/bench/knowledge_bench_public.csv",
    ]


def _inspect_data(args: argparse.Namespace) -> int:
    summaries = [summarize_dataset(path).to_dict() for path in _dataset_paths(Path(args.root))]
    if args.as_json:
        print(json.dumps(summaries, indent=2, ensure_ascii=False))
    else:
        print(f"{'dataset':45} {'rows':>8} {'labeled':>8} {'hallucination rate':>20}")
        for item in summaries:
            rate = "n/a" if item["hallucination_rate"] is None else f"{item['hallucination_rate']:.1%}"
            print(f"{Path(item['path']).name:45} {item['rows']:8d} {item['labeled_rows']:8d} {rate:>20}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    report = verify_repository(args.root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output:
        write_report(args.output, report)
    return 0 if report["status"] == "ready" else 1


def _extract(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    from guardian_of_truth.extraction import extract_csv
    from guardian_of_truth.model_patches import apply_gigachat_patches

    apply_gigachat_patches()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, trust_remote_code=True)
    cache = extract_csv(
        model=model,
        tokenizer=tokenizer,
        input_path=args.input,
        output_path=args.output,
        layers=config.probe_layers,
        model_id=config.model_id,
    )
    print(f"Saved {cache.size} rows to {args.output}")
    return 0


def _merge(args: argparse.Namespace) -> int:
    caches = [FeatureCache.load(path) for path in args.inputs]
    merged = merge_caches(caches)
    merged.save(args.output)
    print(f"Saved {merged.size} rows to {args.output}")
    return 0


def _train(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    training = FeatureCache.load(args.training_cache)
    synthetic = FeatureCache.load(args.synthetic_cache) if args.synthetic_cache else None
    detector = ContrastiveProbeDetector(config).fit(training, synthetic)
    detector.save(args.output)
    print(f"Saved detector with {config.feature_dimension()} features to {args.output}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    detector = ContrastiveProbeDetector.load(args.artifact)
    cache = FeatureCache.load(args.cache)
    score = detector.evaluate(cache)
    print(f"PR-AUC: {score:.6f}")
    return 0


def _score(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    detector = ContrastiveProbeDetector.load(args.artifact)
    if detector.config != config:
        raise ValueError("Artifact configuration does not match --config")

    from guardian_of_truth.data import infer_columns, load_dataset
    from guardian_of_truth.extraction import HiddenStateCollector, extract_single
    from guardian_of_truth.model_patches import apply_gigachat_patches

    apply_gigachat_patches()
    import numpy as np
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    frame = load_dataset(args.input, require_labels=False)
    question_column, answer_column, _ = infer_columns(frame, require_labels=False)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, trust_remote_code=True)
    device = next(model.parameters()).device
    model.eval()

    probabilities: list[float] = []
    fallback_count = 0
    with HiddenStateCollector(model, config.probe_layers) as collector:
        for _, row in tqdm(frame.iterrows(), total=len(frame), desc="Scoring"):
            raw = extract_single(
                model,
                tokenizer,
                collector,
                row[question_column],
                row[answer_column],
                device,
            )
            if raw is None:
                probabilities.append(0.5)
                fallback_count += 1
                continue
            arrays = {key: value.reshape(1, -1) for key, value in raw.items()}
            cache = FeatureCache(arrays=arrays)
            probabilities.append(float(detector.predict_proba(cache)[0]))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"predict_proba": np.asarray(probabilities)}).to_csv(args.output, index=False)
    print(f"Saved {len(probabilities)} predictions to {args.output}")
    if fallback_count:
        print(f"Warning: used the 0.5 fallback for {fallback_count} rows")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "inspect-data": _inspect_data,
        "verify": _verify,
        "extract": _extract,
        "merge-caches": _merge,
        "train": _train,
        "evaluate": _evaluate,
        "score": _score,
    }
    try:
        return handlers[args.command](args)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.error(str(error))
    return 1


if __name__ == "__main__":
    sys.exit(main())
