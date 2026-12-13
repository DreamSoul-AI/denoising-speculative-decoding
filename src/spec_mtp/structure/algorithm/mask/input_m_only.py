"""Committed input-embedding filters with a shared level at every probe slot."""

import math

import torch


class InputMOnlyMaskProvider:
    needs_hidden = False
    protocol = 'input-m-only-v1'

    def __init__(self, num_masks, *, arm, alpha=.1, beta=.99, q_level=None,
                 q_velocity=None, r=None, p0=None, p0_velocity=None, initialization='mean_prompt'):
        if type(num_masks) is not int or num_masks < 1:
            raise ValueError('input_m_only num_masks must be a positive integer')
        if arm not in ('E0', 'EK', 'H1', 'HK'):
            raise ValueError('input_m_only requires arm E0, EK, H1 or HK')
        if initialization not in ('mean_prompt', 'ordered_prompt', 'tail_half_mean'):
            raise ValueError('unknown input_m_only initialization')
        for name, value in (('alpha', alpha), ('beta', beta)):
            if not _finite_number(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be finite and in [0, 1]')
        self.num_masks = num_masks
        self.alpha, self.beta = alpha, beta
        self.initialization = initialization
        self.trend = arm in ('H1', 'HK')
        self.kalman = arm in ('EK', 'HK')
        steady = p0 == 'steady' and arm == 'EK'
        for name, value, required in (
            ('q_level', q_level, self.kalman), ('p0', 0. if steady else p0, self.kalman),
            ('q_velocity', q_velocity, arm == 'HK'), ('p0_velocity', p0_velocity, arm == 'HK'),
        ):
            if required and (not _finite_number(value) or value < 0):
                raise ValueError(f'{arm} requires finite nonnegative {name}')
            if not required and value is not None:
                raise ValueError(f'{name} does not apply to {arm}')
        if self.kalman:
            values = r if isinstance(r, (list, tuple)) else (r,)
            if not values or any(not _finite_number(value) or value <= 0 for value in values):
                raise ValueError(f'{arm} requires positive finite measurement variances')
            self.r = tuple(values) if isinstance(r, (list, tuple)) else r
        elif r is not None:
            raise ValueError(f'r does not apply to {arm}')
        self.q_level, self.q_velocity = q_level, q_velocity
        self.p0, self.p0_velocity = p0, p0_velocity
        self.M = self.V = self.covariance = self.gain = None
        self.committed_steps = 0

    def init_from_prompt(self, prompt_embeds, generator=None):
        observations = prompt_embeds.detach().float()
        if observations.ndim != 2 or min(observations.shape) < 1 or not torch.isfinite(observations).all():
            raise ValueError('input_m_only requires a finite nonempty prompt embedding matrix')
        ordered = self.initialization == 'ordered_prompt'
        if ordered:
            level = observations[0].clone()
        elif self.initialization == 'tail_half_mean':
            level = observations[len(observations) // 2:].mean(0)
        else:
            level = observations.mean(0)
        if not torch.isfinite(level).all():
            raise ValueError('input_m_only initial level overflows float32')
        if self.kalman:
            if isinstance(self.r, tuple) and len(self.r) != level.numel():
                raise ValueError('measurement variances must match the embedding dimension')
            self.measurement_noise = torch.as_tensor(self.r, dtype=torch.float64, device=level.device)
            if self.p0 == 'steady':
                q, noise = self.q_level, self.measurement_noise
                if q == 0:
                    level_variance = torch.zeros_like(level, dtype=torch.float64)
                else:
                    # Positive root of P² + QP - QR = 0, without subtracting close terms.
                    denominator = torch.sqrt(q * (q + 4 * noise)) + q
                    posterior = 2 * q * noise / denominator
                    level_variance = posterior.expand_as(level).clone()
                    if not (torch.isfinite(denominator).all() and torch.isfinite(level_variance).all()):
                        raise ValueError('steady input_m_only covariance became nonfinite')
            else:
                level_variance = torch.full_like(level, self.p0, dtype=torch.float64)
            self.covariance = level_variance
            if self.trend:
                self.covariance = torch.stack((level_variance, torch.zeros_like(level_variance),
                                               torch.full_like(level_variance, self.p0_velocity)))
        self.M = level
        self.V = torch.zeros_like(level) if self.trend else None
        self.gain = None
        self.committed_steps = 0
        if ordered:
            for observation in observations[1:]:
                self._update(observation)

    def probe_level(self):
        if self.M is None:
            raise RuntimeError('input_m_only must initialize before filling probe slots')
        return self.M

    def masks(self):
        return self.probe_level().repeat(self.num_masks, 1)

    def on_token_committed(self, new_embed, prev_embed):
        self._update(self._committed_embedding(new_embed))
        self.committed_steps += 1

    def _committed_embedding(self, new_embed, *, copy=False):
        if self.M is None:
            raise RuntimeError('input_m_only must initialize before commit')
        observation = new_embed.detach().to(self.M, copy=copy)
        if observation.shape != self.M.shape or not torch.isfinite(observation).all():
            raise ValueError('input_m_only requires a finite matching observation')
        return observation

    def _update(self, observation):
        prediction = self.M + self.V if self.trend else self.M
        innovation = observation - prediction
        level_gain = self.alpha
        trend_gain = self.alpha * (1 - self.beta)
        covariance, gain = self.covariance, self.gain
        if self.kalman:
            noise = self.measurement_noise
            if self.trend:
                level_var, cross, trend_var = covariance
                # Unique entries of each symmetric 2x2 FPFᵀ + Q.
                prior_level = level_var + 2 * cross + trend_var + self.q_level
                prior_cross = cross + trend_var
                prior_trend = trend_var + self.q_velocity
                denominator = prior_level + noise
                gain_m, gain_v = prior_level / denominator, prior_cross / denominator
                # Algebraically equivalent to Joseph correction for H = [1, 0].
                covariance = torch.stack((noise * gain_m, noise * gain_v,
                                          prior_trend - gain_v * prior_cross))
                gain = torch.stack((gain_m, gain_v))
                level_gain, trend_gain = gain.to(innovation)
            else:
                prior = covariance + self.q_level
                gain = prior / (prior + noise)
                covariance = noise * gain
                level_gain = gain.to(innovation)
        level = prediction + level_gain * innovation
        trend = self.V + trend_gain * innovation if self.trend else None
        state = level if trend is None else torch.stack((level, trend))
        if not torch.isfinite(state).all():
            raise ValueError('input_m_only state became nonfinite')
        self.M, self.V, self.covariance, self.gain = level, trend, covariance, gain


class RoundLastInputMaskProvider(InputMOnlyMaskProvider):
    """Keep E0's old-state decay and put each round's new mass on its last commit."""

    def __init__(self, num_masks, *, arm, alpha=.1, initialization='mean_prompt'):
        if arm != 'E0':
            raise ValueError('round-last weighting requires fixed E0')
        super().__init__(num_masks, arm=arm, alpha=alpha, initialization=initialization)

    def init_from_prompt(self, prompt_embeds, generator=None):
        super().init_from_prompt(prompt_embeds, generator)
        self._pending_embedding = None
        self._pending_count = 0
        self.last_probe_group_size = 0

    def on_token_committed(self, new_embed, prev_embed):
        if self.committed_steps == 0:
            super().on_token_committed(new_embed, prev_embed)
        else:
            self._pending_embedding = self._committed_embedding(new_embed, copy=True)
            self._pending_count += 1
            self.committed_steps += 1

    def masks_for_tree(self, tree):
        # The decoder reaches this hook only when it will assemble another probe block.
        n = self._pending_count
        self.last_probe_group_size = n
        if n == 1:
            self._update(self._pending_embedding)
        elif n > 1:
            gain = 1 - (1 - self.alpha)**n
            level = self.M + gain * (self._pending_embedding - self.M)
            if not torch.isfinite(level).all():
                raise ValueError('round-last input_m_only state became nonfinite')
            self.M = level
        self._pending_embedding = None
        self._pending_count = 0
        return self.masks().unsqueeze(0).expand(1 + tree.num_nodes, -1, -1)


class PromptNormInputMaskProvider(InputMOnlyMaskProvider):
    """Keep E0's state and normalize only the shared readout amplitude."""

    def __init__(self, num_masks, *, arm, alpha=.1, initialization='mean_prompt'):
        if arm != 'E0':
            raise ValueError('prompt median readout requires fixed E0')
        super().__init__(num_masks, arm=arm, alpha=alpha, initialization=initialization)

    def init_from_prompt(self, prompt_embeds, generator=None):
        super().init_from_prompt(prompt_embeds, generator)
        self.target_probe_norm = torch.linalg.vector_norm(prompt_embeds.detach(), dim=1, dtype=torch.float64).median()

    def probe_level(self):
        level = super().probe_level()
        return _probe_with_norm(level, self.target_probe_norm, level)


class LastVisibleDirectionMaskProvider(InputMOnlyMaskProvider):
    """Read the latest visible direction at the scale of the unchanged E0 state."""

    def __init__(self, num_masks, *, arm, alpha=.1, initialization='mean_prompt'):
        if arm != 'E0':
            raise ValueError('last-visible readout requires fixed E0')
        super().__init__(num_masks, arm=arm, alpha=alpha, initialization=initialization)

    def init_from_prompt(self, prompt_embeds, generator=None):
        super().init_from_prompt(prompt_embeds, generator)
        self.visible_embedding = prompt_embeds[-1].detach().to(self.M, copy=True)

    def on_token_committed(self, new_embed, prev_embed):
        observation = self._committed_embedding(new_embed, copy=True)
        self._update(observation)
        self.visible_embedding = observation
        self.committed_steps += 1

    def probe_level(self):
        level = super().probe_level()
        return _probe_with_norm(self.visible_embedding, torch.linalg.vector_norm(level, dtype=torch.float64), level)


def _probe_with_norm(vector, target_norm, fallback):
    precise = vector.to(dtype=torch.float64)
    norm = torch.linalg.vector_norm(precise)
    active = (norm > 0) & (target_norm > 0)
    safe_norm = torch.where(active, norm, 1.)
    scaled = (precise * (target_norm / safe_norm)).to(fallback.dtype)
    return torch.where(active, scaled, fallback)


def _finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
