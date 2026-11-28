"""Two spaces and six methods. Status lives in COMBINATIONS.

Output order0, difference, Holt and the two-state filter have a state
recurrence here and no selected adapter. The factory refuses to run them.
Input trajectories reuse the Joseph step in input_coordinate.py. That module
stays the historical implementation and is not a registered method name.
Output Jason follows the right-multiply update in the workspace file
frontier_gain.py under jason-534a79f9. That file is workspace evidence.
"""

import hashlib
import math

import torch

from spec_mtp.structure.algorithm.mask.input_coordinate import covariance_step
from spec_mtp.structure.algorithm.mask.providers import ESPMaskProvider


SPACES = ('input', 'output')
METHODS = ('esp', 'order0', 'difference', 'holt', 'kalman', 'jason')

COMBINATIONS = {
    ('input', 'esp'): {
        'status': 'implementable',
        'formula_id': 'esp-input-mean-lam',
        'adapter': 'direct_embedding',
    },
    ('output', 'esp'): {
        'status': 'decision_pending',
        'formula_id': None,
        'adapter': None,
        'execution': 'not_implemented',
        'candidates': (
            'alias-of-input-esp-baseline',
            'hidden-level-update-same-as-order0-if-observation-matches',
        ),
        'reason': 'the cell stays; the input-ESP alias and a hidden level update are different and neither is selected',
    },
    ('input', 'order0'): {
        'status': 'implementable',
        'formula_id': 'order0-input-ema-level',
        'adapter': 'direct_embedding',
        'equivalent_to': 'esp-input-mean-lam when alpha equals lam and both update committed input embeddings from the prompt mean',
    },
    ('output', 'order0'): {
        'status': 'adapter_pending',
        'formula_id': 'order0-state-ema-level',
        'state_math': 'M <- M + alpha*(y-M); V = 0; slot = M',
        'adapter': None,
        'execution': 'not_implemented',
        'reason': 'the level recurrence is defined; the observation and the mask-write versus output-head adapter are not selected',
    },
    ('input', 'difference'): {
        'status': 'implementable',
        'formula_id': 'difference-input-smoothed-level-latest-innovation',
        'adapter': 'direct_embedding',
        'level_origin': 'smoothed_M',
        'velocity_innovation': 'latest_observation',
    },
    ('output', 'difference'): {
        'status': 'adapter_pending',
        'formula_id': 'difference-state-smoothed-level-latest-innovation',
        'state_math': 'M <- M + alpha*(y-M); V <- beta*V + (1-beta)*(y-last); slot = M + d*V',
        'adapter': None,
        'execution': 'not_implemented',
        'reason': 'smoothed-M difference is defined; it is not the legacy last-anchor EMA, and no output adapter is selected',
    },
    ('input', 'holt'): {
        'status': 'implementable',
        'formula_id': 'holt-input-alpha-alpha-one-minus-beta',
        'adapter': 'direct_embedding',
        'level_gain': 'alpha',
        'velocity_gain': 'alpha*(1-beta)',
    },
    ('output', 'holt'): {
        'status': 'adapter_pending',
        'formula_id': 'holt-state-alpha-alpha-one-minus-beta',
        'state_math': 'residual = y-(M+V); M <- M+V+alpha*residual; V <- V+alpha*(1-beta)*residual',
        'adapter': None,
        'execution': 'not_implemented',
        'reason': 'Holt gains are defined; the observation and the output adapter are not selected',
    },
    ('input', 'kalman'): {
        'status': 'implementable',
        'formula_id': 'kalman-input-two-state-joseph',
        'adapter': 'direct_embedding',
        'state': 'two_state_shared_2x2',
        'level_only': 'not_applicable',
        'process_noise': 'diag(q_level, q_velocity)',
        'measurement_noise': 'scalar R',
        'initial_covariance': 'p0 * I_2',
    },
    ('output', 'kalman'): {
        'status': 'adapter_pending',
        'formula_id': 'kalman-state-two-state-joseph',
        'state_math': 'shared 2x2 Joseph; F=[[1,1],[0,1]]; H=[1,0]; Q=diag(q_level,q_velocity); scalar R; P0=p0*I',
        'adapter': None,
        'execution': 'not_implemented',
        'reason': 'the two-state filter is not the legacy scalar random walk, and no output adapter is selected',
    },
    ('input', 'jason'): {
        'status': 'degenerate',
        'formula_id': 'jason-input-same-position-identity-zero',
        'adapter': 'direct_embedding',
        'scope': 'same_position_known_bonus',
        'future_slots': 'pending',
        'reason': 'K=[I; 0] recovers the known bonus embedding when the probe is the placeholder; it is not a forecast',
    },
    ('output', 'jason'): {
        'status': 'implementable',
        'formula_id': 'jason-output-first-slot-head',
        'adapter': 'output_head',
        'scope': 'first_slot_only',
        'fit': 'offline_cross_round_K_required',
        'reason': 'a missing K blocks this cell locally; other slots are not filled by Jason',
    },
    }


class CombinationUnavailable(ValueError):
    def __init__(self, space, method, status, reason):
        self.space = space
        self.method = method
        self.status = status
        super().__init__(f'{space}/{method} is {status}: {reason}')


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


class TrajectoryState:
    """Input-embedding state. Prediction origin for difference is smoothed M."""

    def __init__(self, kind, alpha, beta, q_level, q_velocity, r, p0):
        self.kind = kind
        self.alpha, self.beta = alpha, beta
        self.q_level, self.q_velocity, self.r, self.p0 = q_level, q_velocity, r, p0
        self.M = self.V = self.last_observation = None
        self.covariance = self.gain = self.process_noise = None
        self.measurement_noise = None
        self.committed_steps = 0

    def init_anchor(self, observations):
        if observations.ndim != 2 or min(observations.shape) < 1 or not torch.isfinite(observations).all():
            raise ValueError('trajectory state requires a finite nonempty observation matrix')
        self.M = observations.float().mean(0)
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
        other = TrajectoryState(self.kind, self.alpha, self.beta, self.q_level, self.q_velocity, self.r, self.p0)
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
            raise RuntimeError('trajectory state must be initialized before update')
        y = y.detach().to(device=self.M.device, dtype=torch.float32)
        if y.shape != self.M.shape or not torch.isfinite(y).all():
            raise ValueError('trajectory state requires a finite matching observation')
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
            raise ValueError('nonfinite trajectory update')
        self.M, self.V = next_M, next_V
        if self.kind == 'kalman':
            self.covariance, self.gain = covariance, gain
        self.last_observation = y.clone()
        self.committed_steps += 1

    def predict_slots(self, num_masks):
        if self.M is None:
            raise RuntimeError('trajectory state must be initialized before prediction')
        distances = torch.arange(1, num_masks + 1, dtype=self.M.dtype, device=self.M.device)
        return self.M[None, :] + distances[:, None] * self.V[None, :]

    def effective_gains(self):
        if self.kind == 'holt':
            return {'level': self.alpha, 'velocity': self.alpha * (1.0 - self.beta)}
        if self.kind == 'kalman':
            if self.gain is None:
                return {'level': None, 'velocity': None}
            level, velocity = self.gain.tolist()
            return {'level': level, 'velocity': velocity}
        if self.kind == 'order0':
            return {'level': self.alpha, 'velocity': 0.0}
        return {'level': self.alpha, 'velocity': 1.0 - self.beta}


class InputTrajectoryProvider:
    needs_hidden = False
    input_coordinate = False
    reads_final_hidden = False

    def __init__(self, kind, num_masks, embedding_table, *, alpha=0.1, beta=0.9,
                 q_level=0.01, q_velocity=0.0001, r=1.0, p0=1.0):
        if kind not in ('order0', 'difference', 'holt', 'kalman'):
            raise ValueError('input trajectory kind must be order0, difference, holt or kalman')
        if type(num_masks) is not int or num_masks < 1:
            raise ValueError('num_masks must be a positive integer')
        alpha, beta = _finite('alpha', alpha), _finite('beta', beta)
        q_level, q_velocity = _finite('q_level', q_level), _finite('q_velocity', q_velocity)
        r, p0 = _finite('r', r), _finite('p0', p0)
        if not 0 <= alpha <= 1 or not 0 <= beta <= 1:
            raise ValueError('alpha and beta must be in [0, 1]')
        if min(q_level, q_velocity, p0) < 0 or r <= 0:
            raise ValueError('Q and P0 must be nonnegative and R must be positive')
        self.kind = kind
        self.method = 'kalman' if kind == 'kalman' else kind
        self.space = 'input'
        self.applicability = COMBINATIONS[('input', self.method)]
        self.num_masks = num_masks
        self.embedding_table = embedding_table
        self.alpha, self.beta = alpha, beta
        self.q_level, self.q_velocity, self.r, self.p0 = q_level, q_velocity, r, p0
        self.state = TrajectoryState(kind, alpha, beta, q_level, q_velocity, r, p0)

    def init_from_prompt(self, prompt_embeds, generator=None):
        del generator
        self.state = TrajectoryState(
            self.kind, self.alpha, self.beta, self.q_level, self.q_velocity, self.r, self.p0)
        self.state.init_anchor(prompt_embeds.detach())

    def masks(self):
        return self.state.predict_slots(self.num_masks).to(dtype=self.embedding_table.dtype)

    def on_token_committed(self, new_embed, prev_embed):
        del prev_embed
        self.state.commit(new_embed)

    def proxy_slots(self, observations):
        """Local clone only. decode/loop.py does not call this."""
        if observations.ndim != 2 or observations.shape[1] != self.embedding_table.shape[1]:
            raise ValueError('proxy observations must be [owners, hidden]')
        local = self.state.clone()
        rows = []
        for index in range(observations.shape[0]):
            rows.append(local.predict_slots(self.num_masks))
            local.commit(observations[index])
        rows.append(local.predict_slots(self.num_masks))
        return torch.stack(rows).to(dtype=self.embedding_table.dtype)

    def effective_gains(self):
        return self.state.effective_gains()


def input_jason_same_position(probe, placeholder, bonus_embedding):
    """K = [I; 0]. Equal probe and placeholder yield the known bonus embedding."""
    probe = probe.detach().float().reshape(-1)
    placeholder = placeholder.detach().float().reshape(-1)
    bonus = bonus_embedding.detach().float().reshape(-1)
    if probe.shape != placeholder.shape or probe.shape != bonus.shape:
        raise ValueError('input Jason degeneration needs matching embedding vectors')
    if not torch.isfinite(torch.stack([probe, placeholder, bonus])).all():
        raise ValueError('input Jason degeneration needs finite embeddings')
    return probe + (bonus - placeholder)


class InputJasonDegeneration:
    needs_hidden = False
    input_coordinate = False
    reads_final_hidden = False
    space = 'input'
    method = 'jason'

    def __init__(self, num_masks, embedding_table):
        if type(num_masks) is not int or num_masks < 1:
            raise ValueError('num_masks must be a positive integer')
        self.num_masks = num_masks
        self.embedding_table = embedding_table
        self.applicability = COMBINATIONS[('input', 'jason')]

    def init_from_prompt(self, prompt_embeds, generator=None):
        del generator
        self.prompt_mean = prompt_embeds.detach().float().mean(0)

    def same_position(self, probe, placeholder, bonus_embedding):
        return input_jason_same_position(probe, placeholder, bonus_embedding)

    def masks(self):
        raise CombinationUnavailable(
            'input', 'jason', 'pending',
            'future input targets are not defined; same-position degeneration does not forecast')

    def on_token_committed(self, new_embed, prev_embed):
        del new_embed, prev_embed
        return None


def tensor_sha256(tensor):
    """SHA256 of shape text plus contiguous float32 CPU bytes. Not a checkpoint file hash."""
    cloned = tensor.detach().to(dtype=torch.float32, device='cpu').contiguous()
    digest = hashlib.sha256()
    digest.update(repr(tuple(cloned.shape)).encode('utf-8'))
    digest.update(cloned.numpy().tobytes())
    return digest.hexdigest()


def _hex64(name, value):
    if not isinstance(value, str) or len(value) != 64 or any(ch not in '0123456789abcdef' for ch in value):
        raise ValueError(f'{name} must be 64 lowercase hex characters')
    return value


JASON_PROBE = 'final_norm_first_slot'
JASON_READOUT_TARGET = 'token_after_bonus'
JASON_FIT_TARGET = 'next_root_final_norm_hidden_residual'


def admit_offline_k(payload, hidden, device):
    """Admit a read-only K. Missing metadata blocks; paths are not opened.

    fit_target is the hidden residual used to explain K. readout_target is the
    token distribution produced by the output head. calibration_origin is only
    a declared string. This function does not fit K or open a calibration file.
    """
    if not isinstance(payload, dict):
        raise CombinationUnavailable('output', 'jason', 'blocked', 'offline K payload must be a mapping')
    if 'K' not in payload or payload['K'] is None:
        raise CombinationUnavailable('output', 'jason', 'blocked', 'offline K is missing')
    gain = payload['K']
    if isinstance(gain, str):
        raise CombinationUnavailable('output', 'jason', 'blocked', 'a K path is not read; there is no download or training')
    if not torch.is_tensor(gain):
        raise CombinationUnavailable('output', 'jason', 'blocked', 'offline K must be a tensor')
    matrix = gain.detach()
    if matrix.shape != (hidden + 1, hidden) or not torch.isfinite(matrix.float()).all():
        raise CombinationUnavailable('output', 'jason', 'blocked', 'offline K must be a finite [hidden+1, hidden] tensor')
    required = (
        'tensor_sha256', 'calibration_origin', 'model_weights_sha256',
        'probe', 'label', 'fit_target', 'readout_target',
    )
    missing = [key for key in required if key not in payload or payload[key] in (None, '')]
    if missing:
        raise CombinationUnavailable(
            'output', 'jason', 'blocked',
            'offline K is blocked until tensor hash, calibration origin, model-weight hash, '
            'probe, label, fit_target and readout_target are supplied')
    if not isinstance(payload['calibration_origin'], str):
        raise CombinationUnavailable('output', 'jason', 'blocked', 'calibration_origin must be a non-empty string')
    if payload['probe'] != JASON_PROBE:
        raise CombinationUnavailable(
            'output', 'jason', 'blocked', 'the implemented probe is final_norm_first_slot')
    if payload['readout_target'] != JASON_READOUT_TARGET or payload['label'] != payload['readout_target']:
        raise CombinationUnavailable(
            'output', 'jason', 'blocked',
            'readout_target is token_after_bonus; label names that readout and is not the fit target')
    if payload['fit_target'] != JASON_FIT_TARGET:
        raise CombinationUnavailable(
            'output', 'jason', 'blocked',
            'fit_target is the next-root final-norm hidden residual, not the token readout')
    digest = tensor_sha256(matrix)
    if _hex64('tensor_sha256', payload['tensor_sha256']) != digest:
        raise CombinationUnavailable('output', 'jason', 'blocked', 'tensor_sha256 does not match the K bytes')
    stored = matrix.to(dtype=torch.float32, device=device).contiguous().clone()
    return {
        'K': stored,
        'tensor_sha256': digest,
        'calibration_origin': payload['calibration_origin'],
        'model_weights_sha256': _hex64('model_weights_sha256', payload['model_weights_sha256']),
        'probe': payload['probe'],
        'label': payload['label'],
        'fit_target': payload['fit_target'],
        'readout_target': payload['readout_target'],
    }


def output_jason_first_slot(probe, placeholder, bonus_embedding, gain, head):
    """z = h + [e(b) - m; 1] K, then the existing output head."""
    probe = probe.detach().float().reshape(-1)
    placeholder = placeholder.detach().float().reshape(-1)
    bonus = bonus_embedding.detach().float().reshape(-1)
    matrix = gain.detach().float()
    hidden = probe.numel()
    if matrix.shape != (hidden + 1, hidden) or placeholder.shape != probe.shape or bonus.shape != probe.shape:
        raise ValueError('output Jason K must be [hidden+1, hidden] and match the probe')
    if not torch.isfinite(matrix).all() or not torch.isfinite(torch.stack([probe, placeholder, bonus])).all():
        raise ValueError('output Jason inputs must be finite')
    innovation = torch.cat([bonus - placeholder, probe.new_ones(1)])
    corrected = probe + innovation @ matrix.to(device=probe.device)
    return head(corrected.to(dtype=head.weight.dtype)).reshape(-1)


class OutputJasonProvider:
    """ESP placeholders, then a first-slot output-head replacement. K is read-only."""

    needs_hidden = False
    input_coordinate = False
    reads_final_hidden = True
    space = 'output'
    method = 'jason'

    def __init__(self, num_masks, embedding_table, admitted, generator=None, mask_cfg=None):
        if type(num_masks) is not int or num_masks < 1:
            raise ValueError('num_masks must be a positive integer')
        cfg = dict(mask_cfg or {})
        self.esp = ESPMaskProvider(
            num_masks=num_masks,
            embedding_table=embedding_table,
            init=cfg.get('init', 'mean_prompt'),
            lam=cfg.get('lam', 0.1),
            update=cfg.get('update', True),
            offset_scale=cfg.get('offset_scale', 5.0),
            generator=generator,
        )
        self.num_masks = num_masks
        self.embedding_table = embedding_table
        self.K = admitted['K']
        self.tensor_sha256 = admitted['tensor_sha256']
        self.calibration_origin = admitted['calibration_origin']
        self.model_weights_sha256 = admitted['model_weights_sha256']
        self.probe_name = admitted['probe']
        self.label_name = admitted['label']
        self.fit_target = admitted['fit_target']
        self.readout_target = admitted['readout_target']
        self.applied = 0
        self._diagnostic_limit = 0
        self.diagnostics = []
        self._bound = False
        self.applicability = COMBINATIONS[('output', 'jason')]

    def enable_diagnostics(self, limit):
        """Keep at most `limit` CPU rows. Zero is the default and stores nothing."""
        if type(limit) is not int or limit < 0:
            raise ValueError('diagnostic limit must be a nonnegative integer')
        self._diagnostic_limit = limit
        self.diagnostics = []

    def bind_session(self, model):
        from spec_mtp.structure.api.decode_api import require_output_calibration
        try:
            _head, actual = require_output_calibration(model)
        except RuntimeError as exc:
            raise CombinationUnavailable(
                'output', 'jason', 'blocked',
                'the session cannot identify parameter bytes or an output head') from exc
        if actual != self.model_weights_sha256:
            raise CombinationUnavailable(
                'output', 'jason', 'blocked', 'model_weights_sha256 does not match this session')
        self._bound = True

    def init_from_prompt(self, prompt_embeds, generator=None):
        self.diagnostics = []
        self.esp.init_from_prompt(prompt_embeds, generator=generator)

    def masks(self):
        return self.esp.masks()

    def on_token_committed(self, new_embed, prev_embed):
        self.esp.on_token_committed(new_embed, prev_embed)

    def revise_first_slot_logits(self, mask_logits, probe, placeholder, bonus_embedding, head):
        if not self._bound:
            raise CombinationUnavailable('output', 'jason', 'blocked', 'offline K is not bound to a session')
        if self._diagnostic_limit:
            if len(self.diagnostics) >= self._diagnostic_limit:
                raise RuntimeError('first-slot diagnostics reached their bound')
            self.diagnostics.append({
                'probe': probe.detach().to(device='cpu', dtype=torch.float32).reshape(-1).clone(),
                'placeholder': placeholder.detach().to(device='cpu', dtype=torch.float32).reshape(-1).clone(),
                'bonus': bonus_embedding.detach().to(device='cpu', dtype=torch.float32).reshape(-1).clone(),
            })
        revised = mask_logits.clone()
        revised[0] = output_jason_first_slot(
            probe, placeholder, bonus_embedding, self.K, head).to(dtype=mask_logits.dtype)
        self.applied += 1
        return revised


def _trajectory_config(spec_cfg):
    cfg = dict(spec_cfg.get('trajectory') or {})
    allowed = {'alpha', 'beta', 'q_level', 'q_velocity', 'r', 'p0'}
    if not set(cfg) <= allowed:
        raise ValueError('spec.trajectory has an unknown field')
    return cfg


def _esp_from_spec(spec_cfg, embedding_table, generator):
    mask_cfg = spec_cfg.get('mask') or {}
    if not isinstance(mask_cfg, dict):
        raise ValueError('spec.mask must be a mapping')
    return ESPMaskProvider(
        num_masks=int(spec_cfg.get('num_masks', 1)),
        embedding_table=embedding_table,
        init=mask_cfg.get('init', 'mean_prompt'),
        lam=mask_cfg.get('lam', 0.1),
        update=mask_cfg.get('update', True),
        offset_scale=mask_cfg.get('offset_scale', 5.0),
        generator=generator,
    )


def uses_space_matrix(spec_cfg):
    method = str(spec_cfg.get('method', 'esp')).lower()
    if method == 'input_coordinate' or method in {'order0', 'difference', 'holt', 'jason'}:
        return True
    if spec_cfg.get('kalman_model') is not None:
        return True
    if 'space' in spec_cfg:
        return True
    return False


def build_space_method(spec_cfg, embedding_table, generator=None):
    method = str(spec_cfg.get('method', 'esp')).lower()
    if method == 'input_coordinate':
        raise CombinationUnavailable(
            'input', 'input_coordinate', 'not_applicable',
            'input_coordinate is not a registered method; input_coordinate.py remains historical')
    space = str(spec_cfg.get('space', 'input')).lower()
    if spec_cfg.get('kalman_model') is not None and method != 'kalman':
        raise ValueError('kalman_model belongs to the kalman cell')
    if space not in SPACES or method not in METHODS:
        raise ValueError(f'unsupported space/method: {space}/{method}')
    if method == 'kalman' and space == 'input' and spec_cfg.get('kalman_model') != 'two_state':
        raise CombinationUnavailable(
            'input', 'kalman', 'blocked',
            'the two-state cell requires kalman_model=two_state; omitting space keeps the historical scalar random walk')
    if method == 'kalman' and spec_cfg.get('kalman_model') not in (None, 'two_state'):
        raise ValueError('kalman_model must be two_state for this cell')
    if spec_cfg.get('ema') is not None or spec_cfg.get('coordinate') is not None or spec_cfg.get('output') is not None:
        raise ValueError('legacy ema, coordinate or output settings are not consumed by a space/method cell')
    if method == 'kalman' and spec_cfg.get('kalman') is not None:
        raise ValueError('two-state kalman does not read the legacy scalar kalman settings')
    record = COMBINATIONS[(space, method)]
    if record.get('execution') == 'not_implemented':
        raise CombinationUnavailable(space, method, record['status'], record['reason'])
    if method == 'esp':
        provider = _esp_from_spec(spec_cfg, embedding_table, generator)
        provider.space = 'input'
        provider.method = 'esp'
        provider.applicability = record
        return provider
    if method == 'jason' and space == 'input':
        if spec_cfg.get('jason') is not None:
            raise ValueError('input Jason does not take a fitted K')
        return InputJasonDegeneration(int(spec_cfg.get('num_masks', 1)), embedding_table)
    if method == 'jason':
        cfg = spec_cfg.get('jason')
        allowed = {
            'K', 'tensor_sha256', 'calibration_origin', 'model_weights_sha256',
            'probe', 'label', 'fit_target', 'readout_target',
        }
        if not isinstance(cfg, dict) or not set(cfg) <= allowed:
            raise CombinationUnavailable(
                'output', 'jason', 'blocked',
                'offline K payload is required; this path does not fit K or fill other slots')
        admitted = admit_offline_k(cfg, int(embedding_table.shape[1]), embedding_table.device)
        mask_cfg = spec_cfg.get('mask') or {}
        return OutputJasonProvider(
            int(spec_cfg.get('num_masks', 1)), embedding_table, admitted, generator, mask_cfg)
    if spec_cfg.get('mask') is not None:
        raise ValueError('input trajectory uses spec.trajectory, not spec.mask')
    kind = 'kalman' if method == 'kalman' else method
    return InputTrajectoryProvider(
        kind, int(spec_cfg.get('num_masks', 1)), embedding_table, **_trajectory_config(spec_cfg))
