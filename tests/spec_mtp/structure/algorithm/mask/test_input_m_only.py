"""CPU equations for shared-level input probes."""

from types import SimpleNamespace

import pytest
import torch

from spec_mtp.structure.algorithm.mask.input_m_only import (
    InputMOnlyMaskProvider,
    LastVisibleDirectionMaskProvider,
    PromptNormInputMaskProvider,
    RoundLastInputMaskProvider,
)
from spec_mtp.structure.algorithm.mask.trajectory import covariance_step


@pytest.mark.parametrize('trend', [False, True], ids=['EK', 'HK'])
def test_kalman_matches_dimensionwise_reference(trend):
    initial = dict(q_level=.03, p0=.10, r=[.7, 1.4])
    if trend:
        initial.update(q_velocity=.02, p0_velocity=.04)
    provider = InputMOnlyMaskProvider(2, arm='HK' if trend else 'EK', **initial)
    prompt = torch.tensor([[1., -1.], [3., -3.]])
    provider.init_from_prompt(prompt)
    levels = prompt.mean(0).double()
    velocities = torch.zeros(2, dtype=torch.float64)
    covariance = [torch.diag(torch.tensor([.10, .04], dtype=torch.float64)) for _ in range(2)]
    process = torch.diag(torch.tensor([.03, .02], dtype=torch.float64))
    scalar_p = torch.full((2,), .10, dtype=torch.float64)
    measurements = torch.tensor([.7, 1.4], dtype=torch.float64)
    for observation in (torch.tensor([3., 1.]), torch.tensor([7., 5.]), torch.tensor([1., -3.])):
        provider.on_token_committed(observation, prompt[-1])
        if trend:
            updates = [covariance_step(p, process, r) for p, r in zip(covariance, measurements)]
            covariance = [p for p, _ in updates]
            gain_m, gain_v = torch.stack([gain for _, gain in updates], dim=1)
            levels += velocities
            residual = observation - levels
            velocities += gain_v * residual
            levels += gain_m * residual
            torch.testing.assert_close(provider.V, velocities.float())
            torch.testing.assert_close(provider.covariance, torch.stack([
                torch.stack([p[0, 0], p[0, 1], p[1, 1]]) for p in covariance], dim=1))
        else:
            prior = scalar_p + .03
            gain_m = prior / (prior + measurements)
            scalar_p = (1 - gain_m) * prior
            levels += gain_m * (observation - levels)
            torch.testing.assert_close(provider.covariance, scalar_p)
            assert provider.V is None
        assert gain_m[0] != gain_m[1]
        torch.testing.assert_close(provider.masks(), levels.float().repeat(2, 1))


def test_holt_beta_conventions_and_pure_readout():
    provider = InputMOnlyMaskProvider(2, arm='H1', alpha=.25, beta=.5)
    prompt = torch.tensor([[0.], [4.]])
    provider.init_from_prompt(prompt)
    levels, velocity = prompt.mean(0), torch.tensor([0.])
    for observation in (torch.tensor([6.]), torch.tensor([8.])):
        updated = .75 * (levels + velocity) + .25 * observation
        velocity = .5 * velocity + .5 * (updated - levels)
        levels = updated
        provider.on_token_committed(observation, prompt[-1])
        torch.testing.assert_close(provider.V, velocity)
        provider.masks().zero_()
        torch.testing.assert_close(provider.masks(), levels.repeat(2, 1))
    assert provider.committed_steps == 2 and provider.covariance is None


def test_ordered_prompt_enters_state_once_and_does_not_count_as_commits():
    provider = InputMOnlyMaskProvider(2, arm='E0', alpha=.25, initialization='ordered_prompt')
    provider.init_from_prompt(torch.tensor([[0.], [4.], [8.]]))
    torch.testing.assert_close(provider.masks(), torch.full((2, 1), 2.75))
    assert provider.committed_steps == 0 and provider.V is None and provider.covariance is None


@pytest.mark.parametrize('observations,expected', [([0., 3., 6., 9.], 7.5), ([0., 3., 6., 9., 12.], 9.)])
def test_tail_half_mean_changes_only_initial_ema_state(observations, expected):
    provider = InputMOnlyMaskProvider(2, arm='E0', alpha=.1, initialization='tail_half_mean')
    prompt = torch.tensor(observations).unsqueeze(1)
    provider.init_from_prompt(prompt)
    torch.testing.assert_close(provider.masks(), torch.full((2, 1), expected))
    assert provider.committed_steps == 0
    provider.on_token_committed(torch.tensor([15.]), prompt[-1])
    torch.testing.assert_close(provider.masks(), torch.full((2, 1), .9 * expected + .1 * 15.))
    assert provider.committed_steps == 1


def test_round_last_keeps_prefill_and_singleton_ema_and_preserves_mass():
    base = InputMOnlyMaskProvider(2, arm='E0')
    last = RoundLastInputMaskProvider(2, arm='E0')
    prompt = torch.tensor([[0., 2.], [2., 4.]])
    tree = SimpleNamespace(num_nodes=3)
    for provider in (base, last):
        provider.init_from_prompt(prompt)
        provider.on_token_committed(torch.tensor([3., 7.]), prompt[-1])
    assert torch.equal(last.masks_for_tree(tree)[0], base.masks())
    for provider in (base, last):
        provider.on_token_committed(torch.tensor([5., -2.]), torch.zeros(2))
    assert torch.equal(last.masks_for_tree(tree)[0], base.masks())
    before = last.M.clone()
    first = torch.tensor([-1., 3.])
    final = torch.tensor([9., 1.])
    for provider in (base, last):
        provider.on_token_committed(first, torch.zeros(2))
        provider.on_token_committed(final, first)
    assert torch.equal(last.M, before)
    masks = last.masks_for_tree(tree)
    expected = .81 * before + .19 * final
    torch.testing.assert_close(masks, expected.expand(4, 2, -1))
    torch.testing.assert_close(base.M, .81 * before + .09 * first + .1 * final)
    assert last.last_probe_group_size == 2
    assert last.committed_steps == base.committed_steps == 4


def test_prompt_norm_changes_amplitude_without_changing_ema_state():
    prompt = torch.tensor([[0., 3.], [4., 0.]])
    base = InputMOnlyMaskProvider(2, arm='E0')
    normalized = PromptNormInputMaskProvider(2, arm='E0')
    for provider in (base, normalized):
        provider.init_from_prompt(prompt)
    torch.testing.assert_close(normalized.masks(), torch.tensor([[2.4, 1.8], [2.4, 1.8]]))
    for provider in (base, normalized):
        provider.on_token_committed(torch.tensor([1., -2.]), prompt[-1])
    assert torch.equal(base.M, normalized.M) and base.committed_steps == normalized.committed_steps == 1
    mask = normalized.masks()[0]
    torch.testing.assert_close(mask, base.M * (3 / base.M.norm()))
    torch.testing.assert_close(mask.norm(), torch.tensor(3.))
    for provider in (base, normalized):
        provider.on_token_committed(torch.tensor([40., 0.]), prompt[-1])
    assert base.M.norm() > 3
    assert torch.equal(base.M, normalized.M)
    torch.testing.assert_close(normalized.masks()[0], base.M * (3 / base.M.norm()))


@pytest.mark.parametrize('prompt', [torch.tensor([[1., 0.], [-1., 0.]]),
                                    torch.tensor([[0., 0.], [1., 0.]])], ids=['zero-state', 'zero-reference'])
def test_prompt_norm_keeps_readout_for_zero_state_or_reference(prompt):
    provider = PromptNormInputMaskProvider(2, arm='E0')
    provider.init_from_prompt(prompt)
    torch.testing.assert_close(provider.masks(), provider.M.repeat(2, 1), rtol=0, atol=0)


def test_last_visible_changes_only_readout_direction():
    prompt = torch.tensor([[3., 0.], [0., 4.]])
    base = InputMOnlyMaskProvider(2, arm='E0')
    direction = LastVisibleDirectionMaskProvider(2, arm='E0')
    for provider in (base, direction):
        provider.init_from_prompt(prompt)
    torch.testing.assert_close(direction.masks(), torch.tensor([[0., 2.5], [0., 2.5]]))
    for observation, unit in ((torch.tensor([-2., 0.]), torch.tensor([-1., 0.])),
                              (torch.zeros(2), None)):
        for provider in (base, direction):
            provider.on_token_committed(observation, prompt[-1])
        assert torch.equal(direction.M, base.M)
        expected = base.M if unit is None else unit * base.M.norm()
        torch.testing.assert_close(direction.masks(), expected.repeat(2, 1))


@pytest.mark.parametrize('q', [0., .1**2 / .9], ids=['zero-noise', 'nonzero-noise'])
def test_ek_stationary_gain_and_level_match_fixed_vector(q):
    r = torch.tensor([.5, 1., 2.], dtype=torch.float64)
    provider = InputMOnlyMaskProvider(2, arm='EK', q_level=q, p0='steady', r=r.tolist())
    prompt = torch.tensor([[0., 2., 4.], [2., 4., 6.]])
    provider.init_from_prompt(prompt)
    root = (torch.sqrt(q**2 + 4 * q * r) - q) / 2
    fixed_gain = (root + q) / (root + q + r)
    level = prompt.mean(0)
    assert provider.covariance.shape == r.shape
    for step in range(32):
        z = torch.tensor([step, -step, 3 * step], dtype=torch.float32)
        provider.on_token_committed(z, prompt[-1])
        level = level + fixed_gain.float() * (z - level)
        torch.testing.assert_close(provider.covariance, root, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(provider.gain, fixed_gain, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(provider.M, level, atol=0, rtol=0)
