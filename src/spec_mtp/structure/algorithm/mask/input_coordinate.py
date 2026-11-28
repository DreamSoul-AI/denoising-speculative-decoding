"""Map final-norm hidden states into input coordinates and write that vector.

The alignment is fixed per model. Untied weights use one fp32 solve
A = solve(W_out^T W_out + lambda I, W_out^T W_in). Tied weights use A = I.
Lambda has no default: this module does not borrow Jason's frontier ridge
or an unverified LatentMAS value. Anchor, difference-EMA velocity, Holt and
the shared two-state Kalman then run on z = h A. The predicted z is the mask
embedding. Nothing here renormalizes, and the native model norm is not replaced.
"""

import math

import torch


def covariance_step(covariance, process_noise, measurement_noise):
    """One unit-step F=[[1,1],[0,1]], H=[1,0], with Joseph correction."""
    transition = covariance.new_tensor([[1., 1.], [0., 1.]])
    prior = transition @ covariance @ transition.T + process_noise
    gain = prior[:, 0] / (prior[0, 0] + measurement_noise)
    residual_map = torch.eye(2, dtype=covariance.dtype, device=covariance.device)
    residual_map[:, 0] -= gain
    posterior = residual_map @ prior @ residual_map.T + measurement_noise * torch.outer(gain, gain)
    return (posterior + posterior.T) * 0.5, gain


def fit_input_alignment(output_weight, input_weight, lam):
    """fp32 solve. Both weights are [vocab, hidden]. Returns A [hidden, hidden]."""
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not math.isfinite(float(lam)) or float(lam) < 0:
        raise ValueError('input-coordinate lambda must be a finite nonnegative number; it has no default')
    w_out = output_weight.detach().to(dtype=torch.float32)
    w_in = input_weight.detach().to(dtype=torch.float32)
    if w_out.ndim != 2 or w_out.shape != w_in.shape or w_out.shape[1] < 1:
        raise ValueError('untied alignment needs matching finite [vocab, hidden] weights')
    gram = w_out.T @ w_out
    eye = torch.eye(gram.shape[0], dtype=torch.float32, device=gram.device)
    return torch.linalg.solve(gram + float(lam) * eye, w_out.T @ w_in)


class _Trajectory:
    """The verified input-trajectory updates, applied to already mapped z."""

    def __init__(self, kind, alpha, beta, q_level, q_velocity, r, p0):
        self.kind = kind
        self.alpha, self.beta = float(alpha), float(beta)
        self.q_level, self.q_velocity = float(q_level), float(q_velocity)
        self.r, self.p0 = float(r), float(p0)
        self.M = self.V = self.last_observation = None
        self.covariance = self.gain = self.process_noise = None
        self.measurement_noise = None
        self.committed_steps = 0

    def init_anchor(self, observations):
        if observations.ndim != 2 or min(observations.shape) < 1 or not torch.isfinite(observations).all():
            raise ValueError('input-coordinate state requires a finite nonempty observation matrix')
        mean = observations.float().mean(0)
        self.M = mean
        self.V = torch.zeros_like(self.M)
        self.last_observation = observations[-1].float().clone()
        self.committed_steps = 0
        self.covariance = self.gain = None
        if self.kind == 'kalman':
            self.process_noise = torch.diag(torch.tensor(
                [self.q_level, self.q_velocity], dtype=torch.float64))
            self.measurement_noise = self.r
            self.covariance = torch.eye(2, dtype=torch.float64) * self.p0

    def clone(self):
        other = _Trajectory(self.kind, self.alpha, self.beta, self.q_level, self.q_velocity, self.r, self.p0)
        other.M = None if self.M is None else self.M.clone()
        other.V = None if self.V is None else self.V.clone()
        other.last_observation = None if self.last_observation is None else self.last_observation.clone()
        other.covariance = None if self.covariance is None else self.covariance.clone()
        other.gain = None if self.gain is None else self.gain.clone()
        other.process_noise = self.process_noise
        other.measurement_noise = self.measurement_noise
        other.committed_steps = self.committed_steps
        return other

    def commit(self, y):
        if self.M is None:
            raise RuntimeError('input-coordinate state must be initialized before update')
        y = y.detach().to(device=self.M.device, dtype=torch.float32)
        if y.shape != self.M.shape or not torch.isfinite(y).all():
            raise ValueError('input-coordinate state requires a finite matching observation')
        if self.kind in ('order0', 'difference'):
            next_M = self.M + self.alpha * (y - self.M)
            next_V = self.V
            if self.kind == 'difference':
                next_V = self.beta * self.V + (1 - self.beta) * (y - self.last_observation)
        else:
            prediction = self.M + self.V
            residual = y - prediction
            if self.kind == 'holt':
                level_gain, velocity_gain = self.alpha, self.alpha * (1 - self.beta)
            else:
                covariance, gain = covariance_step(self.covariance, self.process_noise, self.measurement_noise)
                level_gain, velocity_gain = gain.tolist()
            next_M = prediction + level_gain * residual
            next_V = self.V + velocity_gain * residual
        if not torch.isfinite(next_M).all() or not torch.isfinite(next_V).all():
            raise ValueError('nonfinite input-coordinate update')
        self.M, self.V = next_M, next_V
        if self.kind == 'kalman':
            self.covariance, self.gain = covariance, gain
        self.last_observation = y.clone()
        self.committed_steps += 1

    def predict_slots(self, num_masks):
        if self.M is None:
            raise RuntimeError('input-coordinate state must be initialized before prediction')
        distances = torch.arange(1, num_masks + 1, dtype=self.M.dtype, device=self.M.device)
        return self.M[None, :] + distances[:, None] * self.V[None, :]


class InputCoordinateOutputProvider:
    """Hidden observations enter as z. Mask rows are those predictions, unchanged."""

    needs_hidden = True
    output_hidden = True
    input_coordinate = True
    applies_mean_norm = False
    protocol = 'input-coordinate-output-v1'

    def __init__(self, num_masks, embedding_table, *, kind='order0', alpha=0.1, beta=0.9,
                 q_level=0.01, q_velocity=0.0001, r=1.0, p0=1.0, tied=False, lam=None,
                 output_weight=None, alignment=None):
        if type(num_masks) is not int or num_masks < 1:
            raise ValueError('input-coordinate num_masks must be a positive integer')
        if kind not in ('order0', 'difference', 'holt', 'kalman'):
            raise ValueError('input-coordinate kind must be order0, difference, holt or kalman')
        numbers = [alpha, beta, q_level, q_velocity, r, p0]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in numbers):
            raise ValueError('input-coordinate parameters must be finite numbers')
        if not 0 <= alpha <= 1 or not 0 <= beta <= 1:
            raise ValueError('input-coordinate requires alpha and beta in [0, 1]')
        if min(q_level, q_velocity, p0) < 0 or r <= 0:
            raise ValueError('input-coordinate requires nonnegative Q/P0 and positive R')
        self.num_masks = num_masks
        self.kind = kind
        self.embedding_table = embedding_table
        self.scale = None
        self.tied = bool(tied)
        self.lam = None if lam is None else float(lam)
        self.alignment = self._resolve_alignment(alignment, output_weight)
        self.state = _Trajectory(kind, alpha, beta, q_level, q_velocity, r, p0)
        self.prefill_masks = None
        self.observed = 0

    def _resolve_alignment(self, alignment, output_weight):
        hidden = int(self.embedding_table.shape[1])
        if alignment is not None:
            matrix = alignment.detach().to(dtype=torch.float32)
            if matrix.shape != (hidden, hidden) or not torch.isfinite(matrix).all():
                raise ValueError('input-coordinate alignment must be a finite [hidden, hidden] matrix')
            return matrix
        if self.tied:
            return torch.eye(hidden, dtype=torch.float32)
        if output_weight is None or self.lam is None:
            raise ValueError('untied input-coordinate alignment needs an explicit lambda and output weight')
        return fit_input_alignment(output_weight, self.embedding_table, self.lam)

    def project(self, hidden):
        h = hidden.detach().to(dtype=torch.float32)
        return h @ self.alignment.to(device=h.device)

    def init_from_prompt(self, prompt_embeds, generator=None):
        if generator is not None:
            self.generator = generator
        self.state = _Trajectory(
            self.kind, self.state.alpha, self.state.beta, self.state.q_level,
            self.state.q_velocity, self.state.r, self.state.p0)
        self.observed = 0
        self.prefill_masks = prompt_embeds.mean(dim=0).expand(self.num_masks, -1).clone()

    def masks(self):
        return self.prefill_masks

    def init_hidden(self, prompt_hidden):
        z = self.project(prompt_hidden)
        if z.ndim != 2:
            raise ValueError('prompt hidden must be [positions, hidden]')
        self.state.init_anchor(z)

    def observe_committed(self, hidden):
        self.state.commit(self.project(hidden))
        self.observed += 1

    def on_token_committed(self, new_embed, prev_embed):
        return None

    def masks_per_owner(self, proxy_hiddens):
        if self.state.M is None or proxy_hiddens.shape != (self.num_masks, self.state.M.numel()):
            raise ValueError('input-coordinate proxy shape mismatch')
        local = self.state.clone()
        rows = []
        for owner in range(self.num_masks + 1):
            rows.append(local.predict_slots(self.num_masks))
            if owner < self.num_masks:
                local.commit(self.project(proxy_hiddens[owner]))
        predicted = torch.stack(rows)
        return predicted.to(dtype=self.embedding_table.dtype)
