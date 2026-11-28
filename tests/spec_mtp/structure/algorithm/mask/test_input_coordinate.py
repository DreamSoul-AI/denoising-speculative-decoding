"""Shape and formula checks for the direct input-coordinate mask path."""

import torch

from spec_mtp.structure.algorithm.decode.loop import SpecDecoder
from spec_mtp.structure.algorithm.mask import build_mask_provider
from spec_mtp.structure.algorithm.mask.input_coordinate import (
    InputCoordinateOutputProvider,
    covariance_step,
    fit_input_alignment,
)
from spec_mtp.structure.model.hf_causal import HFCausalLM
from studies._shared.structure.config import _convert


def test_untied_solve_is_fp32_and_tied_alignment_is_identity():
    torch.manual_seed(3)
    vocab, hidden = 6, 4
    w_out = torch.randn(vocab, hidden)
    w_in = torch.randn(vocab, hidden)
    lam = 0.25
    fitted = fit_input_alignment(w_out, w_in, lam)
    gram = w_out.float().T @ w_out.float() + lam * torch.eye(hidden)
    assert fitted.dtype == torch.float32
    assert torch.allclose(gram @ fitted, w_out.float().T @ w_in.float())
    provider = InputCoordinateOutputProvider(1, w_in, tied=True)
    assert torch.equal(provider.alignment, torch.eye(hidden))
    try:
        InputCoordinateOutputProvider(1, w_in, tied=False)
    except ValueError as exc:
        assert 'lambda' in str(exc)
    else:
        raise AssertionError('untied alignment must refuse a missing lambda')


def test_prediction_is_written_without_added_normalization_or_proxy_commit():
    table = torch.tensor([[3., 0., 0.], [0., 4., 0.]])
    hidden = torch.tensor([[1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
    provider = InputCoordinateOutputProvider(2, table, kind='difference', alpha=0.5, beta=0.5, tied=True)
    provider.init_from_prompt(table)
    provider.init_hidden(hidden)
    committed = provider.state.M.clone(), provider.state.V.clone(), provider.state.committed_steps
    proxy = torch.tensor([[1., 1., 1.], [2., 2., 2.]])
    masks = provider.masks_per_owner(proxy)
    local = provider.state.clone()
    expected = []
    for owner in range(3):
        expected.append(local.predict_slots(2))
        if owner < 2:
            local.commit(proxy[owner])
    expected = torch.stack(expected)
    assert torch.equal(masks, expected)
    scaled = 3.5 * expected / expected.norm(dim=-1, keepdim=True)
    assert not torch.allclose(masks, scaled)
    assert torch.equal(provider.state.M, committed[0])
    assert torch.equal(provider.state.V, committed[1])
    assert provider.state.committed_steps == committed[2]
    provider.observe_committed(torch.tensor([4., 0., 0.]))
    assert provider.observed == 1
    assert provider.state.committed_steps == 1


def test_kalman_commit_uses_the_shared_joseph_step():
    table = torch.eye(2)
    provider = InputCoordinateOutputProvider(
        1, table, kind='kalman', q_level=0.01, q_velocity=0.0001, r=1.0, p0=1.0, tied=True)
    provider.init_hidden(torch.tensor([[1., 0.], [0., 1.]]))
    before = provider.state.covariance.clone()
    mean = provider.state.M.clone()
    posterior, gain = covariance_step(before, provider.state.process_noise, provider.state.measurement_noise)
    provider.observe_committed(torch.tensor([1., 1.]))
    residual = torch.tensor([1., 1.]) - mean
    level, velocity = gain.tolist()
    assert torch.equal(provider.state.covariance, posterior)
    assert torch.allclose(provider.state.M, mean + level * residual)
    assert torch.allclose(provider.state.V, velocity * residual)


def test_native_norm_stays_in_place_and_loop_writes_masks_without_extra_forward():
    torch.manual_seed(7)
    model = HFCausalLM(tiny_config={'vocab_size': 64, 'hidden_size': 32, 'num_layers': 2,
                                    'num_heads': 2, 'num_kv_heads': 1, 'max_position_embeddings': 128})
    captured = {}

    def remember(module, inputs, output):
        captured['before'] = inputs[0].detach().clone()
        captured['after'] = output.detach().clone()

    handle = model.hf.model.norm.register_forward_hook(remember)
    embeds = model.embed(torch.tensor([[1, 2, 3, 4]]))
    out = model(embeds, torch.arange(4).unsqueeze(0), last_hidden_only=True)
    handle.remove()
    assert torch.equal(out.last_hidden_state, captured['after'])
    assert not torch.equal(captured['before'], captured['after'])
    assert not model.hf.model.norm._forward_hooks

    calls = {'n': 0}
    native_norm = model.hf.model.norm
    count_hook = native_norm.register_forward_hook(lambda *_args: calls.__setitem__('n', calls['n'] + 1))
    spec = _convert({'method': 'order0', 'space': 'input', 'num_masks': 2, 'impl': 'naive',
                     'tree': {'mode': 'static', 'branches': [2, 1], 'pruning': False},
                     'trajectory': {'alpha': 0.1}})
    policy = build_mask_provider(spec, model.embedding_table)
    decoder = SpecDecoder(model, spec, _convert({'max_new_tokens': 4, 'temperature': 0.0, 'stop_on_eos': False}),
                          mask_policy=policy)
    _output, stats = decoder.generate(torch.tensor([[1, 2, 3, 4, 5]]))
    count_hook.remove()
    assert model.hf.model.norm is native_norm
    # One joint prefill plus one block forward per logical round. No per-token verification forwards.
    assert calls['n'] == stats['model_forwards']['prefill'] + stats['model_forwards']['block'] + stats['model_forwards']['extra']
    assert stats['model_forwards']['prefill'] == 1
    assert stats['model_forwards']['extra'] == 0
    assert 'input_coordinate_pure_forwards' not in stats
    assert not hasattr(policy, 'consume_probe')


def test_eos_round_does_not_observe_or_add_a_forward():
    torch.manual_seed(7)
    model = HFCausalLM(tiny_config={'vocab_size': 64, 'hidden_size': 32, 'num_layers': 2,
                                    'num_heads': 2, 'num_kv_heads': 1, 'max_position_embeddings': 128})
    calls = {'n': 0}
    count_hook = model.hf.model.norm.register_forward_hook(lambda *_args: calls.__setitem__('n', calls['n'] + 1))
    spec = _convert({'method': 'holt', 'space': 'input', 'num_masks': 1, 'impl': 'naive',
                     'tree': {'mode': 'static', 'branches': [1], 'pruning': False},
                     'trajectory': {'alpha': 0.2, 'beta': 0.8}})
    policy = build_mask_provider(spec, model.embedding_table)
    decoder = SpecDecoder(model, spec, _convert({'max_new_tokens': 6, 'temperature': 0.0, 'stop_on_eos': True}),
                          eos_ids=set(range(64)), mask_policy=policy)
    seen = {'n': 0}
    decoder._is_eos = lambda token: (seen.__setitem__('n', seen['n'] + 1) or seen['n'] > 1)
    _output, stats = decoder.generate(torch.tensor([[1, 2, 3, 4]]))
    count_hook.remove()
    assert calls['n'] == stats['model_forwards']['prefill'] + stats['model_forwards']['block']
    assert stats['model_forwards']['extra'] == 0
    assert stats['decode_calls'] == 1
    assert stats['trace'][-1]['stopped'] is True
    assert stats['trace'][-1]['cache_after'] is None
    assert policy.state.committed_steps == 2


def test_untied_model_uses_the_explicit_test_lambda_and_still_verifies_by_argmax():
    torch.manual_seed(11)
    model = HFCausalLM(tiny_config={'vocab_size': 48, 'hidden_size': 16, 'num_layers': 2,
                                    'num_heads': 2, 'num_kv_heads': 1, 'max_position_embeddings': 64})
    if model.tied_embeddings:
        model.hf.lm_head.weight = torch.nn.Parameter(model.embedding_table.detach().clone() + 0.3)
    assert model.tied_embeddings is False
    lam = 0.5
    spec = _convert({'method': 'esp', 'num_masks': 1, 'impl': 'naive',
                     'tree': {'mode': 'static', 'branches': [1], 'pruning': False}})
    provider = InputCoordinateOutputProvider(
        1, model.embedding_table, kind='kalman', tied=False, lam=lam,
        output_weight=model.hf.lm_head.weight)
    expected = fit_input_alignment(model.hf.lm_head.weight, model.embedding_table, lam)
    assert torch.allclose(provider.alignment, expected)
    decoder = SpecDecoder(model, spec, _convert({'max_new_tokens': 3, 'temperature': 0.0, 'stop_on_eos': False}),
                          mask_policy=provider)
    output, stats = decoder.generate(torch.tensor([[2, 3, 4, 5]]))
    assert output.shape[1] == 7
    assert stats['verification_argmax_audit']['passed'] is True


def test_joint_prefill_cache_includes_prompt_and_masks():
    torch.manual_seed(5)
    model = HFCausalLM(tiny_config={'vocab_size': 32, 'hidden_size': 16, 'num_layers': 2,
                                    'num_heads': 2, 'num_kv_heads': 1, 'max_position_embeddings': 64})
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    spec = _convert({'num_masks': 2, 'impl': 'naive',
                     'tree': {'mode': 'static', 'branches': [1], 'pruning': False}})
    policy = InputCoordinateOutputProvider(2, model.embedding_table, kind='order0', alpha=0.1, tied=True)
    decoder = SpecDecoder(model, spec, _convert({'max_new_tokens': 1, 'temperature': 0.0, 'stop_on_eos': False}),
                          mask_policy=policy)
    lengths = []
    original = model.forward

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        cache = kwargs.get('past_key_values')
        if cache is not None:
            lengths.append(model.cache_len(cache))
        return out

    model.forward = wrapped
    decoder.generate(prompt)
    model.forward = original
    assert lengths[0] == prompt.shape[1] + spec['num_masks']


def test_historical_provider_keeps_the_argmax_audit_on_the_block_walk():
    torch.manual_seed(5)
    model = HFCausalLM(tiny_config={'vocab_size': 32, 'hidden_size': 16, 'num_layers': 2,
                                    'num_heads': 2, 'num_kv_heads': 1, 'max_position_embeddings': 64})
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    cfg = _convert({'max_new_tokens': 4, 'temperature': 0.0, 'stop_on_eos': False})
    spec = _convert({'num_masks': 1, 'impl': 'naive',
                     'tree': {'mode': 'static', 'branches': [2], 'pruning': False}})
    policy = InputCoordinateOutputProvider(1, model.embedding_table, kind='holt', alpha=0.4, beta=0.3, tied=True)
    decoded, stats = SpecDecoder(model, spec, cfg, mask_policy=policy).generate(prompt)
    assert stats['verification_argmax_audit']['passed'] is True
    assert decoded.shape[1] == prompt.shape[1] + cfg['max_new_tokens']
    assert 'input_coordinate_pure_forwards' not in stats
