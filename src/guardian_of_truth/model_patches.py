from __future__ import annotations

_PATCHED = False


def apply_gigachat_patches() -> None:
    """Apply the compatibility patches used by the hackathon checkpoint.

    The function is idempotent and imports Transformers lazily so that CPU-only
    data inspection and classifier tests do not depend on model internals.
    """
    global _PATCHED
    if _PATCHED:
        return

    import torch.nn as nn
    import transformers.models.deepseek_v3.configuration_deepseek_v3 as config_module
    import transformers.models.deepseek_v3.modeling_deepseek_v3 as model_module

    original_config_init = config_module.DeepseekV3Config.__init__

    def patched_config_init(self, *args, **kwargs):
        if "routed_scaling_factor" in kwargs:
            kwargs["routed_scaling_factor"] = float(kwargs["routed_scaling_factor"])
        rope = kwargs.get("rope_scaling")
        if rope:
            for key in ("beta_fast", "beta_slow", "factor"):
                if key in rope and isinstance(rope[key], int):
                    rope[key] = float(rope[key])
        original_config_init(self, *args, **kwargs)

    config_module.DeepseekV3Config.__init__ = patched_config_init

    original_attention_init = model_module.DeepseekV3Attention.__init__

    def patched_attention_init(self, config, layer_idx):
        saved_rank = config.q_lora_rank
        if saved_rank is None:
            config.q_lora_rank = config.hidden_size
        try:
            original_attention_init(self, config, layer_idx)
        finally:
            config.q_lora_rank = saved_rank
        if saved_rank is None:
            del self.q_a_proj
            del self.q_a_layernorm
            del self.q_b_proj
            q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
            self.q_proj = nn.Linear(
                config.hidden_size,
                config.num_attention_heads * q_head_dim,
                bias=config.attention_bias,
            )
            self.q_lora_rank = None

    model_module.DeepseekV3Attention.__init__ = patched_attention_init

    original_attention_forward = model_module.DeepseekV3Attention.forward

    def patched_attention_forward(self, hidden_states, *args, **kwargs):
        if getattr(self, "q_lora_rank", -1) is None:
            self.q_a_proj = nn.Identity()
            self.q_a_layernorm = nn.Identity()
            self.q_b_proj = self.q_proj
            try:
                return original_attention_forward(self, hidden_states, *args, **kwargs)
            finally:
                del self.q_a_proj
                del self.q_a_layernorm
                del self.q_b_proj
        return original_attention_forward(self, hidden_states, *args, **kwargs)

    model_module.DeepseekV3Attention.forward = patched_attention_forward
    _PATCHED = True
