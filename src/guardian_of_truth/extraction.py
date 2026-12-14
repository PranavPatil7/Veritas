from __future__ import annotations

from contextlib import AbstractContextManager
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from guardian_of_truth.cache import FeatureCache
from guardian_of_truth.data import infer_columns, load_dataset
from guardian_of_truth.uncertainty import compute_uncertainty_scalars


class HiddenStateCollector(AbstractContextManager):
    def __init__(self, model: Any, layers: Iterable[int]):
        self.model = model
        self.layers = tuple(layers)
        self.hidden_states: dict[int, torch.Tensor] = {}
        self.handles = []

    def __enter__(self) -> "HiddenStateCollector":
        layer_count = len(self.model.model.layers)
        invalid = [layer for layer in self.layers if layer >= layer_count]
        if invalid:
            raise ValueError(f"Model has {layer_count} layers; invalid probes={invalid}")
        self.hidden_states.clear()
        for layer in self.layers:
            def make_hook(index: int):
                def hook(_module, _inputs, output):
                    value = output[0] if isinstance(output, tuple) else output
                    self.hidden_states[index] = value.detach()
                return hook
            self.handles.append(
                self.model.model.layers[layer].register_forward_hook(make_hook(layer))
            )
        return self

    def clear(self) -> None:
        self.hidden_states.clear()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.hidden_states.clear()


def _input_ids(encoded: Any) -> torch.Tensor:
    return encoded["input_ids"] if isinstance(encoded, dict) else encoded


def extract_single(
    model: Any,
    tokenizer: Any,
    collector: HiddenStateCollector,
    question: str,
    answer: str,
    device: torch.device,
) -> dict[str, np.ndarray] | None:
    prompt_messages = [{"role": "user", "content": question}]
    full_messages = prompt_messages + [{"role": "assistant", "content": answer}]

    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    prompt_ids = _input_ids(prompt)
    prompt_length = int(prompt_ids.shape[1])
    full = tokenizer.apply_chat_template(full_messages, return_tensors="pt")
    full_ids_cpu = _input_ids(full)
    if full_ids_cpu.shape[1] < prompt_length or not torch.equal(
        full_ids_cpu[:, :prompt_length], prompt_ids
    ):
        raise ValueError(
            "The full chat template does not share the generation-prompt prefix; "
            "answer token alignment would be ambiguous"
        )
    full_ids = full_ids_cpu.to(device)
    if full_ids.shape[1] - prompt_length <= 1:
        return None

    collector.clear()
    with torch.inference_mode():
        outputs = model(full_ids, use_cache=False)
    scalars = compute_uncertainty_scalars(outputs.logits, full_ids, prompt_length)
    if scalars is None:
        return None

    result: dict[str, np.ndarray] = {"scalars": scalars}
    sequence_length = full_ids.shape[1]
    for layer in collector.layers:
        if layer not in collector.hidden_states:
            raise RuntimeError(f"Hook for layer {layer} did not capture an output")
        hidden = collector.hidden_states[layer][0]
        result[f"L{layer}"] = hidden[prompt_length - 1].float().cpu().numpy()
        result[f"L{layer}_mean"] = hidden[prompt_length:sequence_length].mean(0).float().cpu().numpy()
    return result


def extract_csv(
    model: Any,
    tokenizer: Any,
    input_path: str | Path,
    output_path: str | Path,
    layers: Iterable[int],
    model_id: str,
) -> FeatureCache:
    frame = load_dataset(input_path, require_labels=False)
    question_column, answer_column, label_column = infer_columns(frame, require_labels=False)
    device = next(model.parameters()).device
    model.eval()

    collected: dict[str, list[np.ndarray]] = {"scalars": []}
    for layer in layers:
        collected[f"L{layer}"] = []
        collected[f"L{layer}_mean"] = []
    labels: list[int] = []
    row_indices: list[int] = []

    with HiddenStateCollector(model, layers) as collector:
        for _, row in tqdm(frame.iterrows(), total=len(frame), desc=f"Extracting {Path(input_path).name}"):
            features = extract_single(
                model=model,
                tokenizer=tokenizer,
                collector=collector,
                question=row[question_column],
                answer=row[answer_column],
                device=device,
            )
            if features is None:
                continue
            for key, value in features.items():
                collected[key].append(value)
            row_indices.append(int(row["source_row_index"]))
            if label_column is not None:
                labels.append(int(row[label_column]))

    arrays = {key: np.stack(values).astype(np.float32) for key, values in collected.items()}
    arrays["row_indices"] = np.asarray(row_indices, dtype=np.int64)
    if label_column is not None:
        arrays["labels"] = np.asarray(labels, dtype=np.int64)
    metadata = {
        "schema_version": 1,
        "model_id": model_id,
        "source_csv": str(input_path),
        "probe_layers": list(layers),
        "rows": len(row_indices),
    }
    arrays["metadata_json"] = np.array(json.dumps(metadata, ensure_ascii=False))
    cache = FeatureCache(arrays=arrays)
    cache.validate(layers, require_labels=label_column is not None)
    cache.save(output_path)
    return cache
