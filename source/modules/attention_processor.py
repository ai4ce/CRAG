from diffusers.models.attention_processor import Attention
import flash_attn
import torch

try:
    import flash_attn_interface

    flash_attn = flash_attn_interface
    print("Using flash attn 3")
except ImportError:
    print("Using flash attn", flash_attn.__version__)


class CragVarlenFlashAttentionProcessor:
    def __init__(self, *, use_triposg_layout: bool = True):
        # TripoSG's pretrained projections expect a head-first packed QKV/KV
        # split (as in TripoSGAttnProcessor2_0); the default keeps it for every
        # existing module and checkpoint. False splits Q/K/V the standard way,
        # for newly initialized projections.
        self.use_triposg_layout = use_triposg_layout

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_k: int | None = None,
        image_rotary_emb: torch.Tensor | None = None,
    ):
        assert cu_seqlens_q is not None, "Must provide cu_seqlens_q for query"
        assert max_seqlen_q is not None, "Must provide max_seqlen_q for query"
        assert attention_mask is None, "Attention mask not supported for variable length attention"
        if encoder_hidden_states is not None:
            assert cu_seqlens_k is not None, "Must provide cu_seqlens_k for key/value"
            assert max_seqlen_k is not None, "Must provide max_seqlen_k for key/value"

        residual = hidden_states

        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
            cu_seqlens_k = cu_seqlens_q
            max_seqlen_k = max_seqlen_q
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        head_dim = key.shape[-1] // attn.heads
        if self.use_triposg_layout:
            # Head-first packed split, exactly as in TripoSGAttnProcessor2_0.
            if not attn.is_cross_attention:
                qkv = torch.cat((query, key, value), dim=-1)
                qkv = qkv.reshape(-1, attn.heads, 3 * head_dim)
                query, key, value = qkv.split(head_dim, dim=-1)
            else:
                kv = torch.cat((key, value), dim=-1)
                kv = kv.reshape(-1, attn.heads, 2 * head_dim)
                key, value = kv.split(head_dim, dim=-1)

        query = query.reshape(-1, attn.heads, head_dim)
        key = key.reshape(-1, attn.heads, head_dim)
        value = value.reshape(-1, attn.heads, head_dim)

        if attn.norm_q is not None:
            query = attn.norm_q(query).to(query.dtype)
        if attn.norm_k is not None:
            key = attn.norm_k(key).to(key.dtype)

        hidden_states = flash_attn.flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_k=max_seqlen_k,
        )

        hidden_states = hidden_states.reshape(-1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        return hidden_states / attn.rescale_output_factor
