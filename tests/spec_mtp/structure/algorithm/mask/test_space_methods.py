"""CPU checks for the twelve space/method cells and the shared verification walk."""

from pathlib import Path

import pytest
import torch

import spec_mtp.structure.algorithm.decode.loop as loop_mod
from spec_mtp.structure.algorithm.decode.loop import (
    ESP_TOKEN_MATCH,
    VERIFICATION_RULES,
    SpecDecoder,
    select_token,
    tree_probs,
)
from spec_mtp.structure.algorithm.decode.tree import build_static_tree
from spec_mtp.structure.algorithm.decode.tree_attention import block_layout, mask_indices_of
from spec_mtp.structure.algorithm.mask.factory import build_mask_provider
from spec_mtp.structure.algorithm.mask.providers import ESPMaskProvider, KalmanMaskProvider
from spec_mtp.structure.algorithm.mask.space_methods import (
    COMBINATIONS,
    JASON_FIT_TARGET,
    JASON_READOUT_TARGET,
    METHODS,
    SPACES,
    CombinationUnavailable,
    input_jason_same_position,
    output_jason_first_slot,
    tensor_sha256,
)
from spec_mtp.structure.api.decode_api import require_output_calibration
from spec_mtp.structure.model.hf_causal import HFCausalLM
from studies._shared.structure.config import _convert


ROOT = Path(__file__).resolve().parents[5]
STRUCTURE = ROOT / 'docs' / '代码结构设计 Code Structure Design 去噪推测解码.md'
PLAN = ROOT / 'docs' / '研究计划 Research Plan 去噪推测解码.md'
ARCHITECTURE = ROOT / 'docs' / '架构设计 Architecture Design 去噪推测解码.md'


def _tiny():
    torch.manual_seed(7)
    return HFCausalLM(tiny_config={
        'vocab_size': 32, 'hidden_size': 16, 'num_layers': 2,
        'num_heads': 2, 'num_kv_heads': 1, 'max_position_embeddings': 64,
    })


def _k_payload(model, gain, **overrides):
    payload = {
        'K': gain,
        'tensor_sha256': tensor_sha256(gain),
        'calibration_origin': 'unit-test-not-a-fit',
        'model_weights_sha256': model.parameter_sha256(),
        'probe': 'final_norm_first_slot',
        'label': 'token_after_bonus',
        'fit_target': JASON_FIT_TARGET,
        'readout_target': JASON_READOUT_TARGET,
    }
    payload.update(overrides)
    return payload


def _spec(**extra):
    body = {'num_masks': 2, 'impl': 'naive',
            'tree': {'mode': 'static', 'branches': [2, 1], 'pruning': False}}
    body.update(extra)
    return _convert(body)


def test_documents_list_the_same_twelve_cells_as_the_code():
    assert len(COMBINATIONS) == 12
    assert set(SPACES) == {'input', 'output'}
    assert set(METHODS) == {'esp', 'order0', 'difference', 'holt', 'kalman', 'jason'}
    structure = STRUCTURE.read_text(encoding='utf-8')
    plan = PLAN.read_text(encoding='utf-8')
    architecture = ARCHITECTURE.read_text(encoding='utf-8')
    for (space, method), record in COMBINATIONS.items():
        token = f'{space}/{method}={record["status"]}'
        assert token in structure, token
        assert token in plan, token
        assert token in architecture, token
        if record['formula_id'] is not None:
            assert record['formula_id'] in structure
        if record.get('state_math'):
            assert record['state_math'] in structure


def test_unavailable_cells_and_unregistered_name_stop_before_a_mask():
    table = torch.eye(4)
    with pytest.raises(CombinationUnavailable, match='not a registered method'):
        build_mask_provider({'method': 'input_coordinate'}, table)
    for method in ('esp', 'order0', 'difference', 'holt', 'kalman'):
        with pytest.raises(CombinationUnavailable) as caught:
            build_mask_provider({'method': method, 'space': 'output'}, table)
        assert caught.value.status in ('decision_pending', 'adapter_pending')
    with pytest.raises(CombinationUnavailable, match='two_state'):
        build_mask_provider({'method': 'kalman', 'space': 'input'}, table)


def test_default_esp_matches_explicit_input_esp_and_order0_with_the_same_update():
    table = torch.tensor([[1., 0., 0.], [0., 2., 0.], [0., 0., 4.]])
    prompt = torch.tensor([[1., 0., 0.], [1., 1., 0.], [0., 1., 1.]])
    committed = torch.tensor([0., 2., 1.])
    plain = build_mask_provider({'method': 'esp', 'num_masks': 2, 'mask': {'lam': 0.25}}, table)
    explicit = build_mask_provider(
        {'method': 'esp', 'space': 'input', 'num_masks': 2, 'mask': {'lam': 0.25}}, table)
    order0 = build_mask_provider(
        {'method': 'order0', 'num_masks': 2, 'trajectory': {'alpha': 0.25}}, table)
    for provider in (plain, explicit, order0):
        provider.init_from_prompt(prompt)
    assert torch.allclose(plain.masks(), explicit.masks())
    assert torch.allclose(plain.masks(), order0.masks())
    for provider in (plain, explicit, order0):
        provider.on_token_committed(committed, prompt[-1])
    assert torch.allclose(plain.masks(), explicit.masks())
    assert torch.allclose(plain.masks(), order0.masks())
    assert isinstance(plain, ESPMaskProvider)
    assert order0.applicability['equivalent_to'].startswith('esp-input-mean-lam')


def test_difference_uses_smoothed_level_and_proxy_does_not_commit():
    table = torch.eye(2)
    provider = build_mask_provider(
        {'method': 'difference', 'num_masks': 2, 'trajectory': {'alpha': 0.5, 'beta': 0.5}}, table)
    provider.init_from_prompt(torch.tensor([[0., 0.], [2., 0.]]))
    provider.on_token_committed(torch.tensor([2., 2.]), table[0])
    level, latest, velocity = provider.state.M.clone(), provider.state.last_observation.clone(), provider.state.V.clone()
    assert not torch.allclose(level, latest)
    slots = provider.masks()
    assert torch.allclose(slots[0], level + velocity)
    assert not torch.allclose(slots[0], latest + velocity)
    before = (provider.state.M.clone(), provider.state.V.clone(), provider.state.committed_steps)
    proxy = provider.proxy_slots(torch.tensor([[1., 0.], [0., 1.]]))
    assert proxy.shape == (3, 2, 2)
    assert torch.equal(provider.state.M, before[0])
    assert torch.equal(provider.state.V, before[1])
    assert provider.state.committed_steps == before[2]
    assert not torch.allclose(proxy[0], proxy[-1])


def test_holt_gains_are_alpha_and_alpha_times_one_minus_beta():
    table = torch.eye(2)
    provider = build_mask_provider(
        {'method': 'holt', 'trajectory': {'alpha': 0.4, 'beta': 0.25}}, table)
    provider.init_from_prompt(torch.tensor([[1., 0.], [0., 1.]]))
    gains = provider.effective_gains()
    assert gains == {'level': 0.4, 'velocity': 0.4 * 0.75}
    mean = provider.state.M.clone()
    provider.on_token_committed(torch.tensor([1., 1.]), mean)
    residual = torch.tensor([1., 1.]) - mean
    assert torch.allclose(provider.state.M, mean + 0.4 * residual)
    assert torch.allclose(provider.state.V, 0.4 * 0.75 * residual)


def test_two_state_kalman_exposes_qrp0_and_is_not_the_scalar_method():
    table = torch.eye(3)
    scalar = build_mask_provider({'method': 'kalman', 'num_masks': 1}, table)
    two_state = build_mask_provider(
        {'method': 'kalman', 'space': 'input', 'kalman_model': 'two_state',
         'trajectory': {'q_level': 0.01, 'q_velocity': 0.0001, 'r': 1.0, 'p0': 1.0}}, table)
    assert type(scalar).__name__ == 'KalmanMaskProvider'
    assert two_state.kind == 'kalman'
    assert two_state.applicability['level_only'] == 'not_applicable'
    two_state.init_from_prompt(torch.tensor([[1., 0., 0.], [0., 1., 0.]]))
    assert torch.equal(two_state.state.process_noise, torch.diag(torch.tensor([0.01, 0.0001], dtype=torch.float64)))
    assert two_state.effective_gains() == {'level': None, 'velocity': None}
    before = two_state.state.covariance.clone()
    two_state.on_token_committed(torch.tensor([1., 1., 0.]), table[0])
    assert two_state.state.covariance.shape == (2, 2)
    assert not torch.equal(two_state.state.covariance, before)
    assert two_state.state.measurement_noise == 1.0
    assert two_state.p0 == 1.0


def test_input_jason_degeneration_is_exact_and_future_slots_stay_pending():
    placeholder = torch.tensor([1., 2., 3.])
    bonus = torch.tensor([4., 0., 1.])
    assert torch.equal(input_jason_same_position(placeholder, placeholder, bonus), bonus)
    probe = placeholder + torch.tensor([0.5, 0., -1.])
    assert torch.equal(input_jason_same_position(probe, placeholder, bonus), probe + bonus - placeholder)
    provider = build_mask_provider({'method': 'jason', 'space': 'input', 'num_masks': 2}, torch.eye(3))
    provider.init_from_prompt(torch.eye(3))
    with pytest.raises(CombinationUnavailable, match='pending'):
        provider.masks()
    with pytest.raises(ValueError, match='fitted K'):
        build_mask_provider({'method': 'jason', 'space': 'input', 'jason': {'K': torch.zeros(4, 3)}}, torch.eye(3))


def test_output_jason_first_slot_uses_the_head_and_leaves_other_slots():
    hidden = 4
    probe = torch.arange(hidden, dtype=torch.float32)
    placeholder = torch.ones(hidden)
    bonus = torch.full((hidden,), 2.)
    gain = torch.zeros(hidden + 1, hidden)
    gain[-1, 0] = 3.
    head = torch.nn.Linear(hidden, 5, bias=True)
    with torch.no_grad():
        head.weight.copy_(torch.arange(5 * hidden, dtype=torch.float32).reshape(5, hidden))
        head.bias.copy_(torch.arange(5, dtype=torch.float32))
    logits = output_jason_first_slot(probe, placeholder, bonus, gain, head)
    innovation = torch.cat([bonus - placeholder, torch.ones(1)])
    expected = head((probe + innovation @ gain).to(head.weight.dtype))
    assert torch.allclose(logits, expected)
    model = _tiny()
    source = torch.eye(17, 16)
    provider = build_mask_provider({
        'method': 'jason', 'space': 'output', 'num_masks': 2,
        'jason': _k_payload(model, source),
        'mask': {'lam': 0.1},
    }, model.embedding_table)
    provider.enable_diagnostics(8)
    source.add_(1)
    assert not torch.allclose(provider.K, source)
    prompt = torch.tensor([[1, 2, 3, 4]])
    spec = _spec(method='jason', space='output')
    decoded, stats = SpecDecoder(
        model, spec, _convert({'max_new_tokens': 4, 'temperature': 0.0, 'stop_on_eos': False}),
        mask_policy=provider).generate(prompt)
    assert decoded.shape[1] == 8
    assert stats['verification_rule'] == ESP_TOKEN_MATCH
    assert stats['verification_argmax_audit']['passed'] is True
    prefill = stats['first_slot_applications'][0]
    assert prefill == {
        'phase': 'prefill', 'probe_index': 4, 'placeholder_slot': 0,
        'owner': None, 'bonus_token': int(decoded[0, 4]),
    }
    mean = model.embed(prompt)[0].float().mean(0)
    assert torch.allclose(provider.diagnostics[0]['placeholder'], mean.cpu())
    assert torch.allclose(provider.diagnostics[0]['bonus'], model.embed(decoded[:, 4:5])[0, 0].float().cpu())
    assert provider.diagnostics[0]['probe'].device.type == 'cpu'
    assert stats['first_slot_logit_updates'] == 1 + sum(not row['stopped'] for row in stats['trace'])
    assert all(item['placeholder_slot'] == 0 for item in stats['first_slot_applications'])
    assert provider.applied == stats['first_slot_logit_updates']
    forwards = stats['model_forwards']
    assert forwards['extra'] == 0
    assert forwards['block'] == stats['decode_calls']


def test_loop_rejects_a_revision_that_changes_another_slot():
    model = _tiny()

    class BadRevision:
        needs_hidden = False
        reads_final_hidden = True
        num_masks = 2

        def init_from_prompt(self, prompt_embeds, generator=None):
            self._masks = prompt_embeds.mean(0).expand(2, -1).clone()

        def masks(self):
            return self._masks

        def on_token_committed(self, new_embed, prev_embed):
            return None

        def revise_first_slot_logits(self, mask_logits, probe, placeholder, bonus_embedding, head):
            changed = mask_logits.clone()
            changed[1] = 0
            return changed

    spec = _spec()
    decoder = SpecDecoder(
        model, spec, _convert({'max_new_tokens': 3, 'temperature': 0.0, 'stop_on_eos': False}),
        mask_policy=BadRevision())
    with pytest.raises(RuntimeError, match='another mask slot'):
        decoder.generate(torch.tensor([[1, 2, 3, 4]]))


def test_sampling_and_greedy_use_the_existing_row_rules():
    logits = torch.tensor([0.2, 4.0, -1.0, 0.5])
    assert select_token(logits, 0.0, None) == 1
    left = torch.Generator().manual_seed(5)
    right = torch.Generator().manual_seed(5)
    chosen = select_token(logits, 0.8, left)
    replay = int(torch.multinomial(tree_probs(logits, 0.8), 1, generator=right).item())
    assert chosen == replay
    flat = torch.zeros(6)
    sample = select_token(flat, 1.0, torch.Generator().manual_seed(2))
    assert sample != int(flat.argmax())


def test_owner_slot_position_and_attention_follow_the_block_layout():
    probs = torch.tensor([[0.1, 0.7, 0.2], [0.6, 0.1, 0.3]])
    tree = build_static_tree(probs, [2, 1], root_token=4, pruning=False)
    attend, relative, owners, size = block_layout(tree, 2)
    assert attend[0] == {0}
    assert relative[0] == 0
    for node in range(tree.num_nodes):
        row = node + 1
        parent = int(tree.parents[node])
        assert attend[row] == attend[parent] | {row}
        assert relative[row] == int(tree.depths[node])
    assert owners[0] == 0 and relative[1 + tree.num_nodes] == 1
    mask_row = 1 + tree.num_nodes
    assert attend[mask_row] == attend[0] | {mask_row}
    assert size == 1 + tree.num_nodes + 2 * (1 + tree.num_nodes)


def test_esp_walk_accounts_forwards_cache_eos_and_budget_without_a_pure_bypass():
    model = _tiny()
    calls = {'n': 0}
    hook = model.hf.model.norm.register_forward_hook(lambda *_args: calls.__setitem__('n', calls['n'] + 1))
    spec = _spec(method='esp', num_masks=1, tree={'mode': 'static', 'branches': [2], 'pruning': False})
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    decoded, stats = SpecDecoder(
        model, spec, _convert({'max_new_tokens': 4, 'temperature': 0.0, 'stop_on_eos': False}),
        mask_policy=build_mask_provider(spec, model.embedding_table)).generate(prompt)
    hook.remove()
    assert calls['n'] == sum(stats['model_forwards'].values())
    assert stats['model_forwards']['prefill'] == 1
    assert stats['model_forwards']['block'] == stats['decode_calls']
    assert stats['model_forwards']['extra'] == 0
    assert stats['verification_rules'] == list(VERIFICATION_RULES)
    assert stats['verification_argmax_audit']['passed'] is True
    assert decoded.shape[1] == 9
    assert 'input_coordinate_pure_forwards' not in stats
    for row in stats['trace']:
        if row['cache_after'] is not None:
            assert row['cache_after'] == row['root_position'] + 1 + len(row['accepted_nodes'])
            assert len(row['committed_tokens']) == len(row['accepted_nodes']) + 1

    short = _tiny()
    _output, budget = SpecDecoder(
        short, spec, _convert({'max_new_tokens': 2, 'temperature': 0.0, 'stop_on_eos': False}),
        mask_policy=build_mask_provider(spec, short.embedding_table)).generate(prompt)
    assert budget['new_tokens'] == 2
    assert sum(len(row['committed_tokens']) for row in budget['trace']) == 1

    stopping = _tiny()
    seen = {'n': 0}
    decoder = SpecDecoder(
        stopping, spec, _convert({'max_new_tokens': 6, 'temperature': 0.0, 'stop_on_eos': True}),
        eos_ids=set(range(32)), mask_policy=build_mask_provider(spec, stopping.embedding_table))
    decoder._is_eos = lambda token: (seen.__setitem__('n', seen['n'] + 1) or seen['n'] > 1)
    _output, eos_stats = decoder.generate(torch.tensor([[1, 2, 3, 4]]))
    assert eos_stats['termination_reason'] == 'eos'
    assert eos_stats['decode_calls'] == 1
    assert eos_stats['trace'][-1]['cache_after'] is None
    assert eos_stats['model_forwards']['extra'] == 0
    assert eos_stats['verification_rule'] == ESP_TOKEN_MATCH


def test_unknown_verification_is_rejected_and_the_default_is_esp_token_match():
    model = _tiny()
    spec = _spec(method='esp', verification='path_score')
    with pytest.raises(ValueError, match='esp_token_match'):
        SpecDecoder(model, spec, _convert({'max_new_tokens': 1}), mask_policy=build_mask_provider(
            {'method': 'esp'}, model.embedding_table))
    with pytest.raises(ValueError, match='disagree'):
        SpecDecoder(model, _spec(method='esp', verification=ESP_TOKEN_MATCH),
                    _convert({'max_new_tokens': 1, 'verification': 'other'}),
                    mask_policy=build_mask_provider({'method': 'esp'}, model.embedding_table))
    bare = _spec(method='esp')
    assert 'verification' not in bare
    decoder = SpecDecoder(model, bare, _convert({'max_new_tokens': 1, 'temperature': 0.0, 'stop_on_eos': False}),
                          mask_policy=build_mask_provider(bare, model.embedding_table))
    assert decoder.verification_rule == ESP_TOKEN_MATCH


def test_offline_k_rejects_missing_path_and_unbound_metadata():
    model = _tiny()
    table = model.embedding_table
    with pytest.raises(CombinationUnavailable, match='missing'):
        build_mask_provider({'method': 'jason', 'space': 'output', 'jason': {'K': None}}, table)
    with pytest.raises(CombinationUnavailable, match='path'):
        build_mask_provider({'method': 'jason', 'space': 'output', 'jason': {'K': 'k.pt'}}, table)
    with pytest.raises(CombinationUnavailable, match='tensor'):
        build_mask_provider({'method': 'jason', 'space': 'output', 'jason': {'K': [0.0]}}, table)
    gain = torch.zeros(17, 16)
    payload = _k_payload(model, gain, tensor_sha256='0' * 64)
    with pytest.raises(CombinationUnavailable, match='tensor_sha256'):
        build_mask_provider({'method': 'jason', 'space': 'output', 'jason': payload}, table)
    payload = _k_payload(model, gain, model_weights_sha256='ab' * 32)
    provider = build_mask_provider({'method': 'jason', 'space': 'output', 'jason': payload}, table)
    with pytest.raises(CombinationUnavailable, match='model_weights_sha256'):
        provider.bind_session(model)
    assert provider.K.device == table.device
    assert provider.K.dtype == torch.float32
    with pytest.raises(CombinationUnavailable, match='finite'):
        build_mask_provider({'method': 'jason', 'space': 'output', 'jason': _k_payload(model, torch.zeros(4, 4))}, table)
    nan = torch.zeros(17, 16)
    nan[0, 0] = float('nan')
    with pytest.raises(CombinationUnavailable, match='finite'):
        build_mask_provider({'method': 'jason', 'space': 'output', 'jason': _k_payload(model, nan)}, table)
    for key, value, message in (
            ('probe', None, 'probe'),
            ('label', None, 'label'),
            ('probe', 'logits', 'final_norm_first_slot'),
            ('label', 'token_class', 'readout_target'),
            ('readout_target', 'token_class', 'readout_target'),
            ('fit_target', 'token_after_bonus', 'fit_target'),
            ('fit_target', None, 'fit_target'),
    ):
        with pytest.raises(CombinationUnavailable, match=message):
            build_mask_provider(
                {'method': 'jason', 'space': 'output', 'jason': _k_payload(model, gain, **{key: value})}, table)
    assert provider.fit_target == JASON_FIT_TARGET
    assert provider.readout_target == JASON_READOUT_TARGET
    assert provider.calibration_origin == 'unit-test-not-a-fit'


def test_loop_does_not_call_proxy_slots_and_legacy_keys_conflict():
    source = (ROOT / 'src' / 'spec_mtp' / 'structure' / 'algorithm' / 'decode' / 'loop.py').read_text(encoding='utf-8')
    assert 'proxy_slots' not in source
    table = torch.eye(3)
    with pytest.raises(ValueError, match='legacy'):
        build_mask_provider({'method': 'order0', 'space': 'input', 'ema': {'beta': 0.9}}, table)
    with pytest.raises(ValueError, match='scalar'):
        build_mask_provider({
            'method': 'kalman', 'space': 'input', 'kalman_model': 'two_state',
            'kalman': {'mode': 'online'},
        }, table)


def _reference_slots(level, velocity, num_masks):
    distances = torch.arange(1, num_masks + 1, dtype=level.dtype)
    return level[None, :] + distances[:, None] * velocity[None, :]


def test_multistep_input_recurrences_match_an_independent_reference():
    prompt = torch.tensor([[0., 2.], [2., 2.]])
    commits = [torch.tensor([1., 0.]), torch.tensor([3., 1.]), torch.tensor([0., 4.])]
    alpha, beta = 0.5, 0.25
    difference = build_mask_provider(
        {'method': 'difference', 'num_masks': 2, 'trajectory': {'alpha': alpha, 'beta': beta}}, torch.eye(2))
    holt = build_mask_provider(
        {'method': 'holt', 'num_masks': 2, 'trajectory': {'alpha': alpha, 'beta': beta}}, torch.eye(2))
    difference.init_from_prompt(prompt)
    holt.init_from_prompt(prompt)
    mean = prompt.float().mean(0)
    assert torch.allclose(difference.state.M, mean)
    assert torch.allclose(difference.state.V, torch.zeros(2))
    assert torch.allclose(difference.state.last_observation, prompt[-1].float())
    assert difference.state.committed_steps == 0
    assert torch.allclose(holt.state.M, mean) and torch.allclose(holt.state.V, torch.zeros(2))
    level, last, velocity = mean.clone(), prompt[-1].float().clone(), torch.zeros(2)
    holt_level, holt_velocity = mean.clone(), torch.zeros(2)
    for observation in commits:
        y = observation.float()
        level = level + alpha * (y - level)
        velocity = beta * velocity + (1 - beta) * (y - last)
        last = y.clone()
        prediction = holt_level + holt_velocity
        residual = y - prediction
        holt_level = prediction + alpha * residual
        holt_velocity = holt_velocity + alpha * (1 - beta) * residual
        difference.on_token_committed(observation, observation)
        holt.on_token_committed(observation, observation)
        assert torch.allclose(difference.state.M, level)
        assert torch.allclose(difference.state.V, velocity)
        assert torch.allclose(difference.state.last_observation, y)
        assert torch.allclose(difference.masks(), _reference_slots(level, velocity, 2))
        assert torch.allclose(holt.state.M, holt_level)
        assert torch.allclose(holt.state.V, holt_velocity)
        assert torch.allclose(holt.masks(), _reference_slots(holt_level, holt_velocity, 2))
    assert not torch.allclose(difference.state.V, torch.zeros(2))
    assert not torch.allclose(holt.state.V, torch.zeros(2))

    for boundary in (0.0, 1.0):
        bounded = build_mask_provider(
            {'method': 'difference', 'num_masks': 2, 'trajectory': {'alpha': boundary, 'beta': beta}}, torch.eye(2))
        bounded.init_from_prompt(prompt)
        reference_level, reference_last = mean.clone(), prompt[-1].float().clone()
        reference_velocity = torch.zeros(2)
        for observation in commits[:2]:
            y = observation.float()
            reference_level = reference_level + boundary * (y - reference_level)
            reference_velocity = beta * reference_velocity + (1 - beta) * (y - reference_last)
            reference_last = y.clone()
            bounded.on_token_committed(observation, observation)
            assert torch.allclose(bounded.state.M, reference_level)
            assert torch.allclose(bounded.state.V, reference_velocity)
            assert torch.allclose(bounded.masks(), _reference_slots(reference_level, reference_velocity, 2))
    with pytest.raises(ValueError, match='alpha'):
        build_mask_provider({'method': 'holt', 'trajectory': {'alpha': -0.1, 'beta': 0.9}}, torch.eye(2))
    with pytest.raises(ValueError, match='alpha'):
        build_mask_provider({'method': 'holt', 'trajectory': {'alpha': 1.1, 'beta': 0.9}}, torch.eye(2))

    q_level, q_velocity, measurement, p0 = 0.01, 0.0001, 1.0, 1.0
    kalman = build_mask_provider({
        'method': 'kalman', 'space': 'input', 'kalman_model': 'two_state',
        'trajectory': {'q_level': q_level, 'q_velocity': q_velocity, 'r': measurement, 'p0': p0},
    }, torch.eye(1))
    series = torch.tensor([[1.], [3.], [2.]])
    kalman.init_from_prompt(series[:2])
    mean = series[:2].float().mean()
    covariance = torch.eye(2, dtype=torch.float64)
    transition = torch.tensor([[1., 1.], [0., 1.]], dtype=torch.float64)
    process = torch.diag(torch.tensor([q_level, q_velocity], dtype=torch.float64))
    level_k, velocity_k = float(mean), 0.0
    for value in (float(series[2]), 0.5):
        prior = transition @ covariance @ transition.T + process
        gain = prior[:, 0] / (prior[0, 0] + measurement)
        eye = torch.eye(2, dtype=torch.float64)
        eye[:, 0] = eye[:, 0] - gain
        covariance = eye @ prior @ eye.T + measurement * torch.outer(gain, gain)
        covariance = (covariance + covariance.T) * 0.5
        residual = value - (level_k + velocity_k)
        level_k = level_k + velocity_k + float(gain[0]) * residual
        velocity_k = velocity_k + float(gain[1]) * residual
        kalman.on_token_committed(torch.tensor([value]), torch.tensor([0.]))
    assert torch.allclose(kalman.state.M, torch.tensor([level_k]))
    assert torch.allclose(kalman.state.V, torch.tensor([velocity_k]))
    assert torch.allclose(kalman.state.covariance, covariance)


def test_legacy_esp_and_scalar_kalman_keep_their_own_updates():
    table = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    prompt = torch.tensor([[1., 0.], [3., 2.], [5., 4.]])
    lam = 0.25
    esp = build_mask_provider({'method': 'esp', 'num_masks': 3, 'mask': {'lam': lam, 'init': 'mean_prompt'}}, table)
    esp.init_from_prompt(prompt)
    level = prompt.mean(0)
    commits = [torch.tensor([0., 1.]), torch.tensor([2., 2.])]
    for commit in commits:
        level = level + lam * (commit - level)
        esp.on_token_committed(commit, prompt[-1])
    assert torch.allclose(esp.masks(), level.expand(3, -1))

    scalar = KalmanMaskProvider(1, table, mode='online', forget=1.0, r_min=1e-6, q_min=1e-8, q_scale=0.01)
    scalar.init_from_prompt(prompt[:2])
    level = prompt[:2].mean(0).clone()
    variance = float((prompt[:2] - level).float().pow(2).mean().clamp_min(1e-6))
    measurement, process, posterior = variance, max(variance * 0.01, 1e-8), variance
    state = level.clone()
    observation = torch.tensor([4., 0.])
    for row in (*prompt[:2], observation):
        predicted = posterior + process
        error = row - state
        gain = predicted / (predicted + measurement)
        state = state + error * gain
        posterior = (1.0 - gain) ** 2 * predicted + gain ** 2 * measurement
    scalar.on_token_committed(observation, prompt[-1])
    assert isinstance(scalar, KalmanMaskProvider)
    assert torch.allclose(scalar.masks()[0], state)


def test_output_jason_decode_uses_the_nonroot_owner_first_slot():
    model = _tiny()
    provider = build_mask_provider({
        'method': 'jason', 'space': 'output', 'num_masks': 2,
        'jason': _k_payload(model, torch.zeros(17, 16)),
    }, model.embedding_table)
    provider.enable_diagnostics(16)
    fed_masks = []
    original_masks = provider.masks
    def remember_masks():
        value = original_masks()
        fed_masks.append(value.detach().float().cpu().clone())
        return value
    provider.masks = remember_masks
    state = {'calls': 0}
    original_forward = model.forward
    original_build = loop_mod.build_tree

    def forward(inputs_embeds, position_ids, **kwargs):
        out = original_forward(inputs_embeds, position_ids, **kwargs)
        state['calls'] += 1
        tree = state.get('tree')
        if state['calls'] == 2 and tree is not None and tree.num_nodes:
            child = tree.tokens[0]
            banned = set(tree.tokens) | {tree.root_token, child}
            bonus = next(token for token in range(model.vocab_size) if token not in banned)
            logits = out.logits.clone()
            logits[0].fill_(-1e4)
            logits[0, 0, child] = 1e4
            logits[0, 1:, bonus] = 1e4
            out.logits = logits
            state['round'] = {
                'tree': tree,
                'child': child,
                'bonus': bonus,
                'hidden': out.last_hidden_state.detach().float().cpu().clone(),
                'positions': position_ids.detach().cpu().clone(),
            }
        return out

    def build_tree(cfg, probs, root):
        tree = original_build(cfg, probs, root)
        state['tree'] = tree
        return tree

    model.forward = forward
    loop_mod.build_tree = build_tree
    try:
        spec = _spec(method='jason', space='output')
        _decoded, stats = SpecDecoder(
            model, spec, _convert({'max_new_tokens': 8, 'temperature': 0.0, 'stop_on_eos': False}),
            mask_policy=provider).generate(torch.tensor([[1, 2, 3, 4]]))
    finally:
        loop_mod.build_tree = original_build
        model.forward = original_forward

    recorded = state['round']
    tree = recorded['tree']
    decode = next(row for row in stats['first_slot_applications'] if row['phase'] == 'decode')
    probe_index = mask_indices_of(tree, 2, 1)[0]
    assert stats['trace'][0]['accepted_nodes'] == [1]
    assert decode['owner'] == 1
    assert decode['probe_index'] == probe_index
    assert decode['placeholder_slot'] == 0
    assert decode['bonus_token'] == recorded['bonus']
    assert stats['trace'][0]['committed_tokens'][0] == recorded['child']
    seen = provider.diagnostics[1]
    assert torch.allclose(seen['probe'], recorded['hidden'][0, probe_index])
    assert torch.allclose(seen['placeholder'], fed_masks[1][0])
    assert torch.allclose(seen['bonus'], model.embed(torch.tensor([[recorded['bonus']]]))[0, 0].float().cpu())
    _attend, relative, _owners, _size = block_layout(tree, 2)
    assert int(recorded['positions'][0, probe_index]) == stats['trace'][0]['root_position'] + relative[probe_index]
    assert stats['model_forwards']['extra'] == 0


def test_jason_diagnostics_are_bounded_and_clear_on_the_next_prompt():
    model = _tiny()
    provider = build_mask_provider({
        'method': 'jason', 'space': 'output',
        'jason': _k_payload(model, torch.zeros(17, 16)),
    }, model.embedding_table)
    provider.bind_session(model)
    logits = torch.zeros(2, model.vocab_size)
    probe, placeholder, bonus = torch.zeros(16), torch.ones(16), torch.full((16,), 2.)
    head = model.output_head()
    provider.revise_first_slot_logits(logits, probe, placeholder, bonus, head)
    assert provider.diagnostics == []
    assert provider.applied == 1
    provider.enable_diagnostics(1)
    provider.revise_first_slot_logits(logits, probe, placeholder, bonus, head)
    assert len(provider.diagnostics) == 1
    assert provider.diagnostics[0]['probe'].device.type == 'cpu'
    with pytest.raises(RuntimeError, match='bound'):
        provider.revise_first_slot_logits(logits, probe, placeholder, bonus, head)
    provider.init_from_prompt(torch.zeros(2, 16))
    assert provider.diagnostics == []
    provider.revise_first_slot_logits(logits, probe, placeholder, bonus, head)
    assert len(provider.diagnostics) == 1


def test_output_calibration_is_optional_and_does_not_read_hf():
    class Capable:
        def output_head(self):
            return torch.nn.Linear(4, 3, bias=False)
        def parameter_sha256(self):
            return 'cd' * 32

    session = Capable()
    assert not hasattr(session, 'hf')
    head, digest = require_output_calibration(session)
    assert digest == 'cd' * 32
    assert head.out_features == 3

    class Missing:
        def embed(self, ids):
            return ids

    with pytest.raises(RuntimeError, match='output_head'):
        require_output_calibration(Missing())

    class EmptyHead:
        def output_head(self):
            return None
        def parameter_sha256(self):
            return 'ab' * 32

    with pytest.raises(RuntimeError, match='output_head is missing'):
        require_output_calibration(EmptyHead())

    model = _tiny()
    provider = build_mask_provider({
        'method': 'jason', 'space': 'output',
        'jason': _k_payload(model, torch.zeros(17, 16)),
    }, model.embedding_table)
    with pytest.raises(CombinationUnavailable, match='output head'):
        provider.bind_session(Missing())
