from __future__ import annotations

import numpy as np
import torch

UNCERTAINTY_FEATURE_NAMES = (
    "logprob_mean",
    "logprob_min",
    "logprob_max",
    "logprob_std",
    "logprob_first",
    "logprob_half_difference",
    "entropy_mean",
    "entropy_max",
    "entropy_min",
    "entropy_std",
    "top1_probability_mean",
    "top1_probability_min",
    "top5_probability_mean",
    "top1_top2_margin_mean",
    "top1_top2_margin_min",
    "perplexity_proxy",
    "answer_token_count",
    "low_logprob_fraction",
)


def compute_uncertainty_scalars(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    answer_start: int,
) -> np.ndarray | None:
    """Compute the 18 aggregate uncertainty features for answer tokens.

    `logits` must have shape ``[1, sequence, vocabulary]`` and `input_ids`
    shape ``[1, sequence]``. `answer_start` is the first answer-token index.
    """
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[0] != 1 or input_ids.shape[0] != 1:
        raise ValueError("Expected logits [1, seq, vocab] and input_ids [1, seq]")
    if logits.shape[1] != input_ids.shape[1]:
        raise ValueError("logits and input_ids sequence lengths differ")
    if answer_start <= 0 or answer_start >= input_ids.shape[1]:
        raise ValueError("answer_start must point inside the sequence and be greater than zero")

    sequence_length = input_ids.shape[1]
    answer_length = sequence_length - answer_start
    if answer_length <= 1:
        return None

    answer_logits = logits[0, answer_start - 1 : sequence_length - 1].float()
    answer_ids = input_ids[0, answer_start:sequence_length]

    log_probs = torch.log_softmax(answer_logits, dim=-1)
    probs = torch.softmax(answer_logits, dim=-1)
    token_log_probs = log_probs.gather(1, answer_ids.unsqueeze(1)).squeeze(1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-10))).sum(dim=-1)
    top1 = probs.max(dim=-1).values
    top5 = probs.topk(min(5, probs.shape[-1]), dim=-1).values.sum(dim=-1)
    top2 = probs.topk(min(2, probs.shape[-1]), dim=-1).values
    margin = top2[:, 0] - (
        top2[:, 1] if top2.shape[1] > 1 else torch.zeros_like(top2[:, 0])
    )

    midpoint = max(1, answer_length // 2)
    first_half = token_log_probs[:midpoint].mean()
    second_half = token_log_probs[midpoint:].mean()

    values = np.array(
        [
            token_log_probs.mean().item(),
            token_log_probs.min().item(),
            token_log_probs.max().item(),
            token_log_probs.std(unbiased=False).item(),
            token_log_probs[0].item(),
            (first_half - second_half).item(),
            entropy.mean().item(),
            entropy.max().item(),
            entropy.min().item(),
            entropy.std(unbiased=False).item(),
            top1.mean().item(),
            top1.min().item(),
            top5.mean().item(),
            margin.mean().item(),
            margin.min().item(),
            torch.exp(-token_log_probs.mean()).item(),
            float(answer_length),
            (token_log_probs < -5.0).float().mean().item(),
        ],
        dtype=np.float32,
    )
    if values.shape != (len(UNCERTAINTY_FEATURE_NAMES),):
        raise RuntimeError("Unexpected uncertainty feature shape")
    if not np.isfinite(values).all():
        raise ValueError("Uncertainty feature vector contains non-finite values")
    return values
