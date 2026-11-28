"""ESP-style speculative decoding engine (generation + parallel verification).

One `generate` call reproduces the ESP loop (Fig. 1):

  prefill   one joint forward of the prompt and k mask tokens. The last
            prompt position yields the next committed token (the first tree
            root); the k mask positions yield the distributions that seed
            the first draft tree. Mask KV entries are evicted afterwards.

  decode    each pass processes one block: [root | draft tree | masks], with
            a tree attention mask and tree position IDs. The same forward
            pass (i) verifies draft tokens by exact match against the base
            model's own prediction chain (lossless, "sample matching"),
            (ii) yields the bonus/correction token, and (iii) produces the
            mask logits — at the masks of the deepest accepted node — that
            seed the next tree. Cache keeps only root + accepted path.

Verification draws one sample per committed token in chain order, so with a
shared torch.Generator the mathematical verifier follows the same sampling
chain. Independent AR equality is audited separately: BF16 forward shapes
can differ numerically. At T0, every committed token records its own forward
argmax. tau = committed tokens (accepted + bonus) per decode call.
"""

from typing import Any, cast
import time
import hashlib
import json
import math

from spec_mtp.structure.api.decode_api import (
    DecodeRequest, DecodeResult, MaskPolicy, HiddenMaskPolicy, ModelSession,
    ObservationSink, Cancel, require_output_calibration,
)

import torch

from spec_mtp.structure.algorithm.decode.tree import (
    add_depth1_branch, build_tree, node_budget_for, replace_weakest_depth1,
)
from spec_mtp.structure.algorithm.decode.tree_attention import (
    DynamicTreeAttentionCache, TreeAttentionCache, build_block_attention, mask_indices_of,
)


def _clock():
    """Wall time is an observation. A broken clock does not stop decoding."""
    try:
        value = time.perf_counter()
    except Exception:
        return None
    if type(value) not in (int, float) or value != value or value in (float('inf'), float('-inf')):
        return None
    return float(value)


def _elapsed(started):
    if started is None:
        return None
    finished = _clock()
    if finished is None:
        return None
    value = finished - started
    if value != value or value < 0 or value in (float('inf'), float('-inf')):
        return None
    return value


def _record_elapsed(stats, key, started):
    value = _elapsed(started)
    if value is not None:
        stats[key] = value


def _fold(total, open_bucket, started):
    """Add one unsynced interval. A broken clock closes the bucket."""
    if not open_bucket:
        return total, False
    piece = _elapsed(started)
    if piece is None:
        return total, False
    return total + piece, True


def _fork_generator(generator: torch.Generator | None) -> torch.Generator | None:
    """Independent Generator with the same current state (None stays None)."""
    if generator is None:
        return None
    fork = torch.Generator(device=generator.device)
    fork.set_state(generator.get_state())
    return fork


def _validate_logits(logits):
    if (torch.isnan(logits) | torch.isposinf(logits)).any() or not torch.isfinite(logits).any(dim=-1).all():
        raise ValueError('logits require a finite candidate per row and no NaN/+inf')


ESP_TOKEN_MATCH = 'esp_token_match'
VERIFICATION_RULES = (
    'greedy_row_argmax',
    'positive_temperature_multinomial',
    'child_token_match',
    'eos_trim',
    'budget_trim',
    'cache_holds_prefix',
    'keep_root_and_accepted_nodes',
)


def resolve_verification(spec_cfg, eval_cfg):
    """The only implemented rule is original ESP token match. Unknown values fail now."""
    spec_value = spec_cfg.get('verification', None)
    eval_value = eval_cfg.get('verification', None)
    if spec_value is not None and eval_value is not None and spec_value != eval_value:
        raise ValueError('spec.verification and eval.verification disagree')
    chosen = ESP_TOKEN_MATCH if spec_value is None and eval_value is None else (
        spec_value if spec_value is not None else eval_value)
    if chosen != ESP_TOKEN_MATCH:
        raise ValueError(
            f'unsupported verification {chosen!r}; the only implemented rule is {ESP_TOKEN_MATCH}')
    return chosen


def _fresh_stats(rule):
    return {'prefill_calls': 0, 'decode_calls': 0, 'accepted': 0,
            'committed': 0, 'hit_context_limit': 0, 'trace': [],
            'attempt_by_depth': [0, 0, 0, 0],
            'accept_by_depth': [0, 0, 0, 0],
            'model_forwards': {'prefill': 0, 'block': 0, 'extra': 0},
            'verification_rule': rule,
            'verification_rules': list(VERIFICATION_RULES),
            'first_slot_logit_updates': 0,
            'first_slot_applications': []}


def _session_output_head(model):
    head, _digest = require_output_calibration(model)
    return head


def select_token(logits_row, temperature, generator):
    """Greedy at temperature 0, else one multinomial draw ("sample matching")."""
    _validate_logits(logits_row)
    if temperature <= 0.0:
        return int(logits_row.argmax(dim=-1).item())
    probs = tree_probs(logits_row, temperature)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _deliver_mask_hidden(provider, out, rows):
    """Hand the final-norm rows to a provider that asked for them.

    Providers without `observe_mask_hidden` are unchanged. The forward keeps
    those rows only when the caller requested `last_hidden_only`.
    """
    hidden_fn = getattr(provider, 'observe_mask_hidden', None)
    if hidden_fn is None:
        return
    hidden = getattr(out, 'last_hidden_state', None)
    if hidden is None:
        raise RuntimeError('mask provider asked for the final hidden, but this forward did not keep it')
    hidden_fn(hidden[0][rows])


def tree_probs(mask_logits, temperature):
    """Candidate-ranking distribution per mask; matches the verifier at T>0."""
    scaled = mask_logits.float() if temperature <= 0.0 else mask_logits.float() / temperature
    if (torch.isfinite(mask_logits) & ~torch.isfinite(scaled)).any():
        raise ValueError('logits overflow during temperature scaling or float32 conversion')
    _validate_logits(scaled)
    return torch.softmax(scaled, dim=-1)


class SpecDecoder:

    def __init__(self, model: ModelSession, spec_cfg, eval_cfg, eos_ids=(), generator=None, *,
                 mask_policy: MaskPolicy, sink: ObservationSink | None = None, cancel: Cancel | None = None):
        self.model = model
        self.verification_rule = resolve_verification(spec_cfg, eval_cfg)
        self.mask_policy = mask_policy
        bind = getattr(mask_policy, 'bind_session', None)
        if bind is not None:
            bind(model)
        self.sink = sink
        self.cancel = cancel or (lambda: False)
        self.was_cancelled = False
        self.committed: list[int] = []
        self.stats: dict[str, Any] = {}
        self.spec_cfg = spec_cfg
        self.eval_cfg = eval_cfg
        self.eos_ids = set(int(e) for e in eos_ids)
        self.generator = generator
        raw_temperature = eval_cfg.get('temperature', 0.0)
        raw_budget = eval_cfg.get('max_new_tokens', 100)
        if type(raw_budget) is not int or raw_budget < 0:
            raise ValueError('max_new_tokens must be a nonnegative integer')
        if isinstance(raw_temperature, bool) or not math.isfinite(raw_temperature) or raw_temperature < 0:
            raise ValueError('temperature must be finite and nonnegative')
        self.temperature = float(raw_temperature)
        self.max_new_tokens = int(eval_cfg.get('max_new_tokens', 100))
        self.stop_on_eos = bool(eval_cfg.get('stop_on_eos', True))
        raw_masks = spec_cfg.get('num_masks', 1)
        if type(raw_masks) is not int or raw_masks < 1:
            raise ValueError('num_masks must be a positive integer')
        self.num_masks = raw_masks

        self.impl = str(spec_cfg.get('impl', 'efficient')).lower()
        tree_mode = str(spec_cfg.get('tree', {}).get('mode', 'dynamic')).lower()
        if self.impl == 'efficient' and tree_mode != 'static':
            # Appendix E: the cached-mask fast path assumes a fixed tree
            # structure; dynamic trees change shape every step.
            raise ValueError('spec.impl=efficient requires spec.tree.mode=static; '
                             'use spec.impl=naive with dynamic trees')
        if self.impl not in ('naive', 'efficient'):
            raise ValueError(f'Unsupported spec.impl: {self.impl}')
        self.output_hidden = bool(mask_policy.needs_hidden)
        self.keep_final_hidden = self.output_hidden or bool(getattr(mask_policy, 'reads_final_hidden', False))
        if self.output_hidden and not model.tied_embeddings and not getattr(mask_policy, 'input_coordinate', False):
            raise ValueError('output_hidden requires actually tied input/output weights')
        self._attn_cache: Any = TreeAttentionCache() if self.impl == 'efficient' else None
        # Dynamic trees: memoised, vectorised build of the same naive mask (perf only).
        # Static + naive keeps the literal builder for the Table 4 timing ablation.
        self._dynamic_attn: Any = DynamicTreeAttentionCache() if tree_mode == 'dynamic' else None

        # Log the realized block complexity (Eq 7) for bookkeeping.
        if tree_mode == 'static':
            widths = [int(b) for b in spec_cfg['tree']['branches']]
            self.nominal_block_complexity = (self.num_masks + 1) * (1 + sum(widths))
        else:
            budget = node_budget_for(int(spec_cfg['block_complexity']), self.num_masks)
            self.nominal_block_complexity = (self.num_masks + 1) * (1 + budget)

    def _revise_first_slot(self, stats, provider, mask_logits, out, probe_index, placeholder,
                            bonus_token, *, phase, owner):
        revise = getattr(provider, 'revise_first_slot_logits', None)
        if revise is None:
            return mask_logits
        hidden = getattr(out, 'last_hidden_state', None)
        if hidden is None:
            raise RuntimeError('first-slot update requested the final hidden, but this forward did not keep it')
        bonus_embed = self.model.embed(torch.tensor([[int(bonus_token)]], device=placeholder.device))[0, 0]
        updated = revise(
            mask_logits, hidden[0, probe_index], placeholder, bonus_embed, _session_output_head(self.model))
        if updated.shape != mask_logits.shape or (
                mask_logits.shape[0] > 1 and not torch.equal(updated[1:], mask_logits[1:])):
            raise RuntimeError('first-slot logit update changed another mask slot')
        stats['first_slot_logit_updates'] += 1
        stats['first_slot_applications'].append({
            'phase': phase,
            'probe_index': int(probe_index),
            'placeholder_slot': 0,
            'owner': None if owner is None else int(owner),
            'bonus_token': int(bonus_token),
        })
        return updated

    def _poll_cancel(self):
        if not self.was_cancelled:
            self.was_cancelled = bool(self.cancel())
        return self.was_cancelled

    def _emit(self, observation):
        if self.sink is not None:
            self.sink.write(observation)

    def _is_eos(self, token):
        return self.stop_on_eos and token in self.eos_ids

    @torch.no_grad()
    def generate(self, prompt_ids):
        """prompt_ids: [1, t]. Returns (output_ids [1, t+n], stats dict)."""
        model = self.model
        _validate_prompt(prompt_ids, model.vocab_size)
        device, dtype = model.device, model.dtype
        min_value = model.min_mask_value()
        prompt_ids = prompt_ids.to(device)
        t = prompt_ids.size(1)
        k = self.num_masks

        # Mask init gets its own Generator, a copy of the sampling generator's
        # current state: sample_embedding noise is the same as when it drew from
        # the shared generator, but token sampling no longer loses those draws,
        # so temperature > 0 stays token-identical to ar_generate.
        provider = self.mask_policy
        # Draft attempts/accepts at depth 1..3. An attempt is a sampled token
        # that had tree children to match; the bonus past the last child is
        # not an attempt. Counted before EOS/budget truncation, same as accepted.
        stats: dict[str, Any] = _fresh_stats(self.verification_rule)

        self.stats = stats
        self.committed = []
        if self.max_new_tokens == 0 or self._poll_cancel():
            stats.update(new_tokens=0, prefill_time=0., decode_time=0.,
                         draft_seconds=0., verify_seconds=0.,
                         termination_reason='cancelled' if self.was_cancelled else 'budget',
                         block_complexity=self.nominal_block_complexity)
            return prompt_ids.clone(), stats
        if t + k > model.max_positions:
            raise ValueError('prompt plus mask slots exceeds context capacity')

        # ---- Prefill: one joint forward of the prompt and k masks. -------
        start = _clock()
        prompt_embeds = model.embed(prompt_ids)[0]                    # [t, d]
        provider.init_from_prompt(prompt_embeds, generator=_fork_generator(self.generator))
        masks = provider.masks().to(dtype)                            # [k, d]
        hidden_kw = {'last_hidden_only': True} if self.keep_final_hidden else {}
        cache = model.new_cache()
        prefill_embeds = torch.cat([prompt_embeds, masks], dim=0).unsqueeze(0)
        position_ids = torch.arange(t + k, device=device).unsqueeze(0)
        out = model(prefill_embeds, position_ids, attention_mask_4d=None,
                    past_key_values=cache, **hidden_kw)
        stats['model_forwards']['prefill'] += 1
        cache = out.past_key_values
        stats['prefill_calls'] = 1
        logits = out.logits[0]                                        # [t+k, V]

        choices = []
        def select_verified(row, forward):
            chosen = select_token(logits[row], self.temperature, self.generator)
            if self.temperature <= 0:
                choices.append({'forward': forward, 'row': row, 'chosen': chosen,
                                'argmax': int(logits[row].argmax(dim=-1).item())})
            return chosen
        root_token = select_verified(t - 1, 0)
        mask_logits = logits[t:t + k].clone()                         # [k, V]
        mask_logits = self._revise_first_slot(
            stats, provider, mask_logits, out, t, masks[0], root_token,
            phase='prefill', owner=None)
        if self.output_hidden:
            cast(HiddenMaskPolicy, provider).init_hidden(out.last_hidden_state[0, :t])
            proxy_hiddens = out.last_hidden_state[0, t:t + k].clone()
            hidden_provider = cast(HiddenMaskPolicy, provider)
            recorded_scale = getattr(hidden_provider, 'scale', None)
            stats['output_hidden_prefill'] = {
                'observed_positions': t,
                'scale': None if recorded_scale is None else float(recorded_scale),
                'state_dtype': 'float32',
                'final_normalized': bool(getattr(hidden_provider, 'applies_mean_norm', True)),
                'input_coordinate': bool(getattr(hidden_provider, 'input_coordinate', False)),
            }
        observe = getattr(provider, 'observe_mask_logits', None)
        for_tree = getattr(provider, 'masks_for_tree', None)
        if observe is not None:
            observe(mask_logits)
        _deliver_mask_hidden(provider, out, slice(t, t + k))
        model.crop_cache(cache, t)                                       # evict masks

        committed = [root_token]
        self.committed = committed
        self._emit({'event': 'commit', 'index': 0, 'token': root_token,
                    'forward': 0, 'row': t - 1,
                    'argmax': int(logits[t - 1].argmax().item()) if self.temperature <= 0 else None})
        prev_token_embed = prompt_embeds[-1]
        root_embed = model.embed(torch.tensor([[root_token]], device=device))[0, 0]
        if not self.output_hidden:
            provider.on_token_committed(root_embed, prev_token_embed)
        prev_token_embed = root_embed
        _record_elapsed(stats, 'prefill_time', start)

        # ---- Decode: simultaneous verification + generation. --------------
        # draft_seconds is tree build and block assembly before model().
        # verify_seconds is that forward plus the sample-matching walk.
        # The forward also seeds the next tree, so the two buckets share one
        # pass. Both clocks are unsynced, same as prefill_time and decode_time.
        decode_start = _clock()
        draft_total = 0.0
        verify_total = 0.0
        draft_open = True
        verify_open = True
        while len(committed) < self.max_new_tokens and not self._is_eos(committed[-1]) and not self._poll_cancel():
            draft_mark = _clock()
            remaining = self.max_new_tokens - len(committed)
            probs = tree_probs(mask_logits, self.temperature)
            tree = build_tree(self.spec_cfg, probs, committed[-1])
            extra = getattr(provider, 'take_extra_branch', None)
            if extra is not None:
                token = extra()
                if token is not None:
                    pruning = bool(self.spec_cfg.get('tree', {}).get('pruning', True))
                    edit = getattr(provider, 'extra_edit', 'append')
                    before_nodes = tree.num_nodes
                    if edit == 'replace':
                        added = replace_weakest_depth1(tree, token, pruning=pruning)
                        if tree.num_nodes != before_nodes:
                            raise RuntimeError('equal-budget replacement changed the draft node count')
                    elif edit == 'append':
                        added = add_depth1_branch(tree, token, pruning=pruning)
                    else:
                        raise ValueError(f'unsupported extra branch edit: {edit}')
                    record = getattr(provider, 'record_branch', None)
                    if record is not None:
                        record(added, tree.num_nodes)
            num_nodes = tree.num_nodes
            cache_len = model.cache_len(cache)
            root_position = t + len(committed) - 1
            assert cache_len == root_position, 'cache must hold exactly the prefix'
            if root_position + 1 + max(tree.depths or [0]) + k > model.max_positions:
                draft_total, draft_open = _fold(draft_total, draft_open, draft_mark)
                stats['hit_context_limit'] = 1
                break

            # Block embeddings: root, node tokens, k masks per owner.
            node_ids = torch.tensor([tree.tokens], dtype=torch.long, device=device)
            node_embeds = model.embed(node_ids)[0] if num_nodes else \
                torch.empty(0, prompt_embeds.size(-1), device=device, dtype=dtype)
            if self.output_hidden:
                depth_masks = cast(HiddenMaskPolicy, provider).masks_per_owner(proxy_hiddens).to(dtype)
                owner_masks = depth_masks[[0] + tree.depths]
            elif for_tree is not None:
                owner_masks = for_tree(tree).to(dtype)
            else:
                masks = provider.masks().to(dtype)
                owner_masks = masks.unsqueeze(0).expand(1 + num_nodes, k, -1)
            block_embeds = torch.cat([
                prev_token_embed.unsqueeze(0),         # root = last committed token
                node_embeds,
                owner_masks.reshape(-1, prompt_embeds.size(-1)),
            ], dim=0).unsqueeze(0)

            if self.impl == 'efficient':
                attn, position_ids = self._attn_cache.get(
                    tree, k, cache_len, root_position, dtype, device, min_value)
            elif self._dynamic_attn is not None:
                attn, position_ids = self._dynamic_attn.get(
                    tree, k, cache_len, root_position, dtype, device, min_value)
            else:
                attn, position_ids = build_block_attention(
                    tree, k, cache_len, root_position, dtype, device, min_value)

            draft_total, draft_open = _fold(draft_total, draft_open, draft_mark)
            verify_mark = _clock()
            out = model(block_embeds, position_ids, attention_mask_4d=attn,
                        past_key_values=cache, **({'last_hidden_only': True} if self.keep_final_hidden else {}))
            stats['model_forwards']['block'] += 1
            cache = out.past_key_values
            logits = out.logits[0]                                    # [block, V]
            stats['decode_calls'] += 1

            # Verify: walk the model's own prediction chain through the tree.
            cur = 0
            accepted_nodes: list[int] = []
            committed_now = []
            while True:
                y = select_verified(cur, stats['decode_calls'])
                committed_now.append(y)
                children = tree.children_of(cur)
                match = None
                for child in children:
                    if tree.tokens[child - 1] == y:
                        match = child
                        break
                depth = len(accepted_nodes) + 1
                if children and depth < len(stats['attempt_by_depth']):
                    stats['attempt_by_depth'][depth] += 1
                    if match is not None:
                        stats['accept_by_depth'][depth] += 1
                if match is None:
                    break
                accepted_nodes.append(match)
                cur = match
            verify_total, verify_open = _fold(verify_total, verify_open, verify_mark)

            choice_offset = len(choices) - len(committed_now)
            stats['accepted'] += len(accepted_nodes)

            # EOS / budget truncation both end generation after this pass.
            stop = False
            for idx, token in enumerate(committed_now):
                if self._is_eos(token):
                    committed_now = committed_now[:idx + 1]
                    stop = True
                    break
            if len(committed_now) > remaining:
                committed_now = committed_now[:remaining]
                stop = True

            for index, token in enumerate(committed_now):
                new_embed = model.embed(torch.tensor([[token]], device=device))[0, 0]
                if not self.output_hidden:
                    provider.on_token_committed(new_embed, prev_token_embed)
                prev_token_embed = new_embed
                committed.append(token)
                stats['committed'] += 1
                record = choices[choice_offset + index] if self.temperature <= 0 else {
                    'forward': stats['decode_calls'], 'row': ([0] + accepted_nodes)[index], 'argmax': None}
                self._emit({'event': 'commit', 'index': len(committed) - 1,
                            'token': token, 'forward': record['forward'],
                            'row': record['row'], 'argmax': record['argmax']})

            finish_round = getattr(provider, 'finish_round', None)
            if finish_round is not None:
                finish_round()

            stats['trace'].append({
                'root_position': root_position, 'cache_before': cache_len,
                'accepted_nodes': list(accepted_nodes), 'committed_tokens': list(committed_now),
                'stopped': stop, 'cache_after': None,
            })
            if self.output_hidden:
                note = getattr(provider, 'note_block_hiddens', None)
                if note is not None:
                    accepted_hiddens = [] if stop else [out.last_hidden_state[0, row] for row in accepted_nodes]
                    note(out.last_hidden_state[0, 0], accepted_hiddens)
                observed = [] if stop else [0] + accepted_nodes
                for block_row in observed:
                    cast(HiddenMaskPolicy, provider).observe_committed(out.last_hidden_state[0, block_row])
                stats['trace'][-1]['output_hidden'] = {
                    'observed_block_rows': observed,
                    'owner_count': int(owner_masks.shape[0]),
                    'slot_count': int(owner_masks.shape[1]),
                    'mask_norm_min': float(owner_masks.float().norm(dim=-1).min()),
                    'mask_norm_max': float(owner_masks.float().norm(dim=-1).max()),
                    'last_owner_diff_from_root': float((owner_masks[-1] - owner_masks[0]).float().norm()),
                }
            if stop:
                break

            # Cache keeps root + accepted path; masks and rejected nodes are evicted.
            model.keep_cache(cache, cache_len, [0] + accepted_nodes)
            stats['trace'][-1]['cache_after'] = model.cache_len(cache)
            probe = getattr(provider, 'consume_probe', None)
            if probe is not None:
                embed = probe()
                if embed is not None:
                    prefix = model.cache_len(cache)
                    position = torch.tensor([[prefix]], device=device)
                    probed = model(embed.reshape(1, 1, -1).to(dtype=dtype), position, past_key_values=cache)
                    stats['model_forwards']['extra'] += 1
                    model.crop_cache(cache, prefix)
                    note = getattr(provider, 'note_extra', None)
                    if note is not None:
                        note(int(probed.logits[0, 0].argmax().item()))

            # Next tree seeds: masks of the deepest accepted node (or root).
            n_star = accepted_nodes[-1] if accepted_nodes else 0
            mask_rows = mask_indices_of(tree, k, n_star)
            mask_logits = logits[mask_rows].clone()
            bonus_token = committed_now[len(accepted_nodes)]
            mask_logits = self._revise_first_slot(
                stats, provider, mask_logits, out, mask_rows[0], owner_masks[n_star, 0],
                bonus_token, phase='decode', owner=n_star)
            if observe is not None:
                observe(mask_logits)
            _deliver_mask_hidden(provider, out, mask_rows)
            if self.output_hidden:
                proxy_hiddens = out.last_hidden_state[0, mask_rows].clone()

        _record_elapsed(stats, 'decode_time', decode_start)
        if draft_open:
            stats['draft_seconds'] = draft_total
        if verify_open:
            stats['verify_seconds'] = verify_total
        stats['new_tokens'] = len(committed)
        stats['termination_reason'] = ('cancelled' if self.was_cancelled else
            'context' if stats['hit_context_limit'] else 'eos' if self._is_eos(committed[-1]) else 'budget')
        stats['block_complexity'] = self.nominal_block_complexity
        output = torch.cat([
            prompt_ids,
            torch.tensor([committed], dtype=torch.long, device=device),
        ], dim=1)
        if self.temperature <= 0:
            records, offset = choices[:1], 1
            for trace in stats['trace']:
                records.extend(choices[offset:offset + len(trace['committed_tokens'])])
                offset += len(trace['accepted_nodes']) + 1
            token_hash = lambda ids: hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            stats['verification_argmax_audit'] = {
                'passed': all(c['chosen'] == c['argmax'] for c in choices),
                'checked_committed_tokens': len(records),
                'selected_tokens_including_trimmed_tail': len(choices),
                'input_sha256': token_hash(prompt_ids[0].tolist()),
                'output_sha256': token_hash(output[0].tolist()), 'committed': records}
        return output, stats


@torch.no_grad()
def ar_generate(model, prompt_ids, eval_cfg, eos_ids=(), generator=None, *, prompt_tokenwise=False):
    """Plain KV-cached autoregressive decoding: the tau/speedup reference and
    the lossless audit target (identical sampling semantics as SpecDecoder).

    The default prefills the whole prompt in one forward. ``prompt_tokenwise``
    feeds that prompt one token at a time, then continues with the same rule.
    """
    temperature = float(eval_cfg.get('temperature', 0.0))
    max_new_tokens = int(eval_cfg.get('max_new_tokens', 100))
    stop_on_eos = bool(eval_cfg.get('stop_on_eos', True))
    eos = set(int(e) for e in eos_ids)

    _validate_prompt(prompt_ids, model.vocab_size)
    if type(eval_cfg.get('max_new_tokens', 100)) is not int or max_new_tokens < 0:
        raise ValueError('max_new_tokens must be a nonnegative integer')
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError('temperature must be finite and nonnegative')
    if max_new_tokens == 0:
        return prompt_ids.clone(), {'ar_calls': 0, 'ar_time': 0., 'ar_new_tokens': 0}
    device = model.device
    prompt_ids = prompt_ids.to(device)
    t = prompt_ids.size(1)
    if t > model.max_positions:
        raise ValueError('prompt exceeds context capacity')
    start = _clock()

    cache = model.new_cache()
    if prompt_tokenwise:
        out = None
        for index in range(t):
            out = model(
                model.embed(prompt_ids[:, index:index + 1]),
                torch.tensor([[index]], dtype=torch.long, device=device),
                attention_mask_4d=None,
                past_key_values=cache,
            )
            cache = out.past_key_values
        calls = t
    else:
        position_ids = torch.arange(t, device=device).unsqueeze(0)
        out = model(model.embed(prompt_ids), position_ids, attention_mask_4d=None,
                    past_key_values=cache)
        cache = out.past_key_values
        calls = 1
    committed = [select_token(out.logits[0, -1], temperature, generator)]

    while len(committed) < max_new_tokens:
        if stop_on_eos and committed[-1] in eos:
            break
        pos = t + len(committed) - 1
        if pos + 1 > model.max_positions:
            break
        ids = torch.tensor([[committed[-1]]], dtype=torch.long, device=device)
        out = model(model.embed(ids),
                    torch.tensor([[pos]], dtype=torch.long, device=device),
                    attention_mask_4d=None, past_key_values=cache)
        cache = out.past_key_values
        committed.append(select_token(out.logits[0, -1], temperature, generator))
        calls += 1

    stats = {'ar_calls': calls, 'ar_new_tokens': len(committed)}
    _record_elapsed(stats, 'ar_time', start)
    output = torch.cat([
        prompt_ids,
        torch.tensor([committed], dtype=torch.long, device=device),
    ], dim=1)
    return output, stats


@torch.no_grad()
def ar_context_logits(model, token_ids, prompt_length, index):
    """Logits that select ``token_ids[index]`` on the whole-prompt KV path.

    The prompt is one forward. Archived continuation tokens before ``index``
    are teacher-forced. This matches ``ar_generate`` with ``prompt_tokenwise``
    left at its default.
    """
    if not torch.is_tensor(token_ids):
        token_ids = torch.tensor([list(token_ids)], dtype=torch.long)
    elif token_ids.ndim == 1:
        token_ids = token_ids.unsqueeze(0)
    _validate_prompt(token_ids, model.vocab_size)
    length = int(token_ids.size(1))
    prompt_length = int(prompt_length)
    index = int(index)
    if prompt_length < 1 or prompt_length > length:
        raise ValueError('prompt_length is outside the reference sequence')
    if index < prompt_length or index >= length:
        raise ValueError('divergence index is outside the continuation')
    device = model.device
    token_ids = token_ids.to(device)
    cache = model.new_cache()
    out = model(
        model.embed(token_ids[:, :prompt_length]),
        torch.arange(prompt_length, device=device).unsqueeze(0),
        attention_mask_4d=None,
        past_key_values=cache,
    )
    cache = out.past_key_values
    logits = out.logits[0, -1]
    for cursor in range(prompt_length, index):
        out = model(
            model.embed(token_ids[:, cursor:cursor + 1]),
            torch.tensor([[cursor]], dtype=torch.long, device=device),
            attention_mask_4d=None,
            past_key_values=cache,
        )
        cache = out.past_key_values
        logits = out.logits[0, -1]
    return logits


def _validate_prompt(prompt_ids, vocab_size):
    if (prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] < 1
            or prompt_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError('prompt must be a nonempty integer token tensor [1, length]')
    if (prompt_ids < 0).any() or (prompt_ids >= vocab_size).any():
        raise ValueError('prompt token outside model vocabulary')


class DecodeFailure(RuntimeError):
    def __init__(self, result):
        super().__init__('decode failed; committed facts are available in result')
        self.result = result


def generate(request: DecodeRequest, model_session: ModelSession, mask_policy: MaskPolicy,
             sink: ObservationSink, cancel: Cancel | None = None) -> DecodeResult:
    """One scientific prompt; no model construction, Run scheduling or retry."""
    generator = torch.Generator(device=model_session.device).manual_seed(request.seed)
    decoder = SpecDecoder(model_session, dict(request.spec),
                          {'max_new_tokens': request.max_new_tokens, 'temperature': request.temperature,
                           'stop_on_eos': request.stop_on_eos}, request.eos_ids, generator,
                          mask_policy=mask_policy, sink=sink, cancel=cancel)
    prompt = torch.tensor([request.prompt.input_ids], dtype=torch.long, device=model_session.device)
    try:
        sink.write({'event': 'header', 'schema': 1, 'run_id': request.run_id,
                    'qid': request.prompt.qid, 'input_ids': list(request.prompt.input_ids),
                    'sources': dict(request.sources), 'temperature': request.temperature})
        output, stats = decoder.generate(prompt)
        reason = stats['termination_reason']
        result = DecodeResult('cancelled' if reason == 'cancelled' else 'completed', reason,
                              tuple(output[0, len(request.prompt.input_ids):].tolist()), stats, True)
        sink.write({'event': 'end', 'execution': result.execution, 'termination_reason': reason,
                    'committed': list(result.committed), 'stats': dict(stats)})
        return result
    except Exception as error:
        partial = DecodeResult('failed', 'error', tuple(decoder.committed), dict(decoder.stats), False)
        raise DecodeFailure(partial) from error
