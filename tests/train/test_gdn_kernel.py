"""`train.gdn_kernel` against the transformers reference. Needs torch and transformers."""
import pytest

torch = pytest.importorskip("torch")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from train import gdn_kernel  # noqa: E402


def inputs(batch, length, seed, k_heads=2, v_heads=4, k_dim=16, v_dim=16, qk_scale=1.0):
    gen = torch.Generator().manual_seed(seed)
    query = qk_scale * torch.randn(batch, length, k_heads, k_dim, generator=gen, dtype=torch.float64)
    key = qk_scale * torch.randn(batch, length, k_heads, k_dim, generator=gen, dtype=torch.float64)
    value = torch.randn(batch, length, v_heads, v_dim, generator=gen, dtype=torch.float64)
    g = -torch.rand(batch, length, v_heads, generator=gen, dtype=torch.float64)
    beta = torch.rand(batch, length, v_heads, generator=gen, dtype=torch.float64)
    return [t.float().requires_grad_(True) for t in (query, key, value, g, beta)]


@pytest.mark.parametrize("length", [1, 63, 64, 65, 200, 513])
@pytest.mark.parametrize("l2norm", [True, False])
def test_values_and_gradients_match_the_reference(length, l2norm):
    reference = modeling.torch_chunk_gated_delta_rule
    assert reference is not gdn_kernel.chunk_gated_delta_rule
    # The model always normalizes keys and queries. Without that, keys of norm
    # about 4 make the recurrence explode and float32 rounding dominates, so
    # the unnormalized case is tested with short keys.
    qk_scale = 1.0 if l2norm else 0.1
    outs, grads = [], []
    for function in (reference, gdn_kernel.chunk_gated_delta_rule):
        tensors = inputs(2, length, seed=length, qk_scale=qk_scale)
        out, state = function(*tensors, use_qk_l2norm_in_kernel=l2norm, output_final_state=True)
        weights = torch.linspace(-1, 1, out.numel()).reshape(out.shape)
        ((out * weights).sum() + state.sum()).backward()
        outs.append((out.detach(), state.detach()))
        grads.append([t.grad for t in tensors])
    assert outs[0][0].shape == (2, length, 4, 16)
    assert torch.allclose(outs[0][0], outs[1][0], rtol=1e-5, atol=1e-6)
    assert torch.allclose(outs[0][1], outs[1][1], rtol=1e-5, atol=1e-6)
    for a, b in zip(*grads):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)


def test_initial_state_and_no_final_state():
    tensors = inputs(1, 100, seed=7)
    state = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected, none_a = modeling.torch_chunk_gated_delta_rule(*tensors, initial_state=state)
        got, none_b = gdn_kernel.chunk_gated_delta_rule(*tensors, initial_state=state)
    assert none_a is None and none_b is None
    assert torch.allclose(expected, got, rtol=1e-5, atol=1e-6)


def test_install_swaps_the_function_and_checks_the_version(monkeypatch):
    import transformers

    original = modeling.torch_chunk_gated_delta_rule
    try:
        monkeypatch.setattr(transformers, "__version__", "0.0.0")
        with pytest.raises(RuntimeError, match="checked against"):
            gdn_kernel.install()
        assert modeling.torch_chunk_gated_delta_rule is original
        monkeypatch.undo()
        if transformers.__version__ in gdn_kernel.CHECKED_TRANSFORMERS:
            gdn_kernel.install()
            assert modeling.torch_chunk_gated_delta_rule is gdn_kernel.chunk_gated_delta_rule
    finally:
        modeling.torch_chunk_gated_delta_rule = original
