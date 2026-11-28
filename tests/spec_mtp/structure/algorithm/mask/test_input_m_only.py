"""CPU equations for shared-level input probes."""

import pytest
import torch

from spec_mtp.structure.algorithm.mask.input_m_only import InputMOnlyMaskProvider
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
