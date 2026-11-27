"""Chunked gated delta rule with a backward pass that is linear in the sequence length.

Qwen3.5 uses Gated DeltaNet layers. Without the optional `flash-linear-attention`
package (it needs a C compiler for its Triton kernels, which the GPU PC does not
have), transformers 5.24.1 falls back to a PyTorch reference implementation,
`transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule`.
Its scan over chunks reads every chunk with `tensor[:, :, i]` and writes the
result with `out[:, :, i] = ...`. Autograd then handles a full-length tensor
for every chunk, so one training step costs O(length^2): measured 1.7 s at
1k tokens, 5.3 s at 2k, 19 s at 4k and 66 s at 8k prompt tokens.

`chunk_gated_delta_rule` below is that function with the scan changed to
`unbind` its inputs once and `stack` its outputs once. The arithmetic and its
order are unchanged, so the forward values are the same; only the autograd
graph differs. `tests/train/test_gdn_kernel.py` compares values and gradients
against the reference.

`install()` swaps it in. It is opt-in (`gdn_kernel: linear_backward` in the
training config) and refuses any transformers version it was not checked with.
"""
from __future__ import annotations

CHECKED_TRANSFORMERS = ("5.24.1",)


def chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size: int = 64,
    initial_state=None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
):
    """Same contract as the transformers reference `torch_chunk_gated_delta_rule`.

    query, key: [batch, length, k_heads, k_dim]; value: [batch, length, v_heads, v_dim];
    g (log decay), beta: [batch, length, v_heads]. Returns the output
    [batch, length, v_heads, v_dim] and the final recurrent state or None.
    """
    import torch
    import torch.nn.functional as F

    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g

    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    query = query * query.shape[-1] ** -0.5

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    if initial_state is None:
        state = torch.zeros(
            (batch_size, num_v_heads, k_head_dim, v_head_dim), dtype=new_values.dtype, device=new_values.device
        )
    else:
        state = initial_state.to(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # The scan over chunks. The reference indexes the chunk dimension inside
    # the loop and assigns into a preallocated output; here every tensor is
    # split once and the outputs are stacked once.
    new_values_c = new_values.unbind(2)
    k_cumdecay_c = k_cumdecay.unbind(2)
    query_c = query.unbind(2)
    intra_c = intra_chunk_attn.unbind(2)
    key_t_c = key.transpose(-1, -2).unbind(2)
    chunk_decay_c = chunk_decay.unbind(2)
    outputs = []
    for i in range(len(new_values_c)):
        v_new = new_values_c[i] - k_cumdecay_c[i] @ state
        outputs.append(query_c[i] @ state + intra_c[i] @ v_new)
        state = state * chunk_decay_c[i] + key_t_c[i] @ v_new
    core_attn_out = torch.stack(outputs, dim=2)

    core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, -1, v_head_dim)[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, (state if output_final_state else None)


def install() -> None:
    """Make Qwen3.5 use `chunk_gated_delta_rule` instead of the reference fallback."""
    import transformers
    from transformers.models.qwen3_5 import modeling_qwen3_5

    if transformers.__version__ not in CHECKED_TRANSFORMERS:
        raise RuntimeError(
            f"train.gdn_kernel was checked against transformers {CHECKED_TRANSFORMERS}, "
            f"found {transformers.__version__}: compare it with the reference again first"
        )
    modeling_qwen3_5.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
