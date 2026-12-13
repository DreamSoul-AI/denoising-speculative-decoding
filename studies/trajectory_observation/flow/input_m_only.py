"""Run the fixed four-arm M-only development comparison on existing local resources."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import torch
from transformers import AutoTokenizer, __version__ as transformers_version

from spec_mtp.audit import audit_run, verify_files, verify_model_files
from spec_mtp.data import render
from spec_mtp.model import HFCausalLM
from spec_mtp.structure.algorithm.decode.loop import generate
from spec_mtp.structure.algorithm.mask import build_mask_provider
from spec_mtp.structure.api.decode_api import DecodeRequest, Prompt
from studies.trajectory_observation.structure.input_state import ProvenanceSink, file_hash, pooled, write_json


DOLLY_SHA256 = '2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec'
PRIOR_SHA256 = 'ef7bbbb3a4cbbdea502e7b21d760b65d8f69f7c194d2687af41d468133d16802'
TREE = {'method': 'input_m_only', 'num_masks': 2, 'block_complexity': 30,
        'impl': 'naive', 'tree': {'mode': 'dynamic', 'pruning': True}}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def freeze_inputs(model, dolly, prior, output):
    if file_hash(dolly) != DOLLY_SHA256 or file_hash(prior) != PRIOR_SHA256:
        raise ValueError('local Dolly or previous development inputs differ from frozen source')
    previous = read_json(prior)['prompts']
    indices = {row['source_index'] for row in previous}
    if len(previous) != 16 or len(indices) != 16:
        raise ValueError('expected sixteen distinct previously used inputs')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    found = {}
    with dolly.open(encoding='utf-8') as stream:
        for index, line in enumerate(stream):
            if index not in indices:
                continue
            item = json.loads(line)
            text = item['instruction']
            if item.get('context'):
                text = f"{item['context']}\n\n{text}"
            token_ids = render(tokenizer, text, True, {'enable_thinking': False})[0].tolist()[-512:]
            found[index] = {'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                            'length': len(token_ids), 'category': item['category'], 'input_ids': token_ids}
    rows = []
    for row in previous:
        index = row['source_index']
        actual = found[index]
        if any(row[key] != actual[key] for key in ('text_sha256', 'length', 'category')):
            raise ValueError(f'historical development prompt {index} changed')
        rows.append({'qid': str(index), **actual})
    write_json(output, {'dolly_revision': 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a',
                        'dolly_sha256': DOLLY_SHA256, 'prior_sha256': PRIOR_SHA256, 'dev': rows})


def freeze_arms(embedding_table):
    alpha, beta = .10, .99
    trend_gain = alpha * (1 - beta)
    with torch.no_grad():
        variance = embedding_table[::37].float().var(dim=0, correction=0)
        median = variance.median()
        if not torch.isfinite(variance).all() or median <= 0:
            raise ValueError('invalid model vocabulary variance')
        r = (variance / median).clamp(.5, 2.).tolist()
        if min(r) == max(r):
            raise ValueError('model-side prior gives identical variances')
    return {
        'E0': {**TREE, 'm_only': {'arm': 'E0', 'alpha': alpha}},
        'EK': {**TREE, 'm_only': {'arm': 'EK', 'q_level': alpha**2 / (1 - alpha), 'r': r, 'p0': .10}},
        'H1': {**TREE, 'm_only': {'arm': 'H1', 'alpha': alpha, 'beta': beta}},
        'HK': {**TREE, 'm_only': {'arm': 'HK', 'q_level': (alpha**2 - (2 - alpha) * trend_gain) / (1 - alpha),
                                'q_velocity': trend_gain**2 / (1 - alpha), 'r': r, 'p0': .10, 'p0_velocity': .0001}},
    }


def check_covariance(provider):
    p = provider.covariance
    if p is None:
        return
    if not torch.isfinite(p).all():
        raise ValueError('nonfinite final covariance')
    if provider.trend:
        level, cross, trend = p
        if torch.any((level < 0) | (trend < 0) | (level * trend - cross.square() < -1e-12)):
            raise ValueError('final 2x2 covariance is not positive semidefinite')
    elif torch.any(p < 0):
        raise ValueError('negative final variance')


def run_prompt(model, arm, spec, item, run_dir, config, sources, model_members, model_info, deadline):
    path = run_dir / f'{item["qid"]}-{arm}.jsonl'
    request = DecodeRequest(Prompt(item['qid'], tuple(item['input_ids']), item['category']), spec,
                            max_new_tokens=config['budget'], eos_ids=tuple(config['eos']), seed=config['seed'],
                            run_id=run_dir.name, sources=sources)
    provider = build_mask_provider(spec, model.embedding_table)
    sink = ProvenanceSink(path, model_members, model_info)
    prefill_levels, steps_at_forward, gain_trace = [], [], []
    earlier_probe_hashes = []
    first_group_probe = None
    prefill_norm_probe = None
    direction_probes = []
    max_block_positions = 0
    decode_positions = 0

    def check_slots(_model, arguments):
        nonlocal max_block_positions, decode_positions, first_group_probe, prefill_norm_probe
        embeds = arguments[0][0]
        first = not steps_at_forward
        hard_count = len(request.prompt.input_ids) if first else len(embeds) // 3
        masks = embeds[hard_count:]
        readout = getattr(provider, 'probe_level', None)
        level = readout() if readout is not None else provider.M
        expected = level.to(embeds).expand(2 if first else hard_count * 2, -1)
        if not torch.equal(masks, expected):
            raise ValueError('forward did not use shared M for all probe slots')
        if config.get('direction_probe_audit'):
            visible = (embeds[hard_count - 1] if first else embeds[0]).float()
            if hasattr(provider, 'visible_embedding') and not torch.equal(visible, provider.visible_embedding):
                raise ValueError('direction did not use the last hard-visible embedding')
            if len(direction_probes) < 2:
                direction_probes.append({'committed_steps': provider.committed_steps, 'state': provider.M.tolist(),
                                         'visible': visible.tolist(), 'readout': level.tolist(),
                                         'input_embedding': masks[0].float().tolist()})
        group_size = provider.committed_steps - steps_at_forward[-1] if len(steps_at_forward) > 1 else 0
        if (hasattr(provider, 'last_probe_group_size') and provider.last_probe_group_size != group_size):
            raise ValueError('round-last weighting did not match actual retained commits')
        if config.get('round_probe_audit') and first_group_probe is None:
            if group_size > 1:
                first_group_probe = {'forward': len(steps_at_forward), 'committed_steps': provider.committed_steps,
                                     'group_size': group_size, 'level': provider.M.tolist(),
                                     'input_embedding': masks[0].float().tolist()}
            else:
                earlier_probe_hashes.append(hashlib.sha256(masks[0].float().cpu().numpy().tobytes()).hexdigest())
        steps_at_forward.append(provider.committed_steps)
        if first:
            if config.get('norm_probe_audit'):
                target = torch.linalg.vector_norm(embeds[:hard_count], dim=1, dtype=torch.float64).median()
                prefill_norm_probe = {'prompt_l2_median': target.item(), 'state': provider.M.tolist(),
                                      'readout': level.tolist(), 'input_embedding': masks[0].float().tolist()}
            if provider.initialization == 'tail_half_mean':
                expected_level = embeds[hard_count // 2:hard_count].float().mean(0)
                if not torch.equal(provider.M, expected_level):
                    raise ValueError('prefill level does not equal the registered tail-window mean')
            prefill_levels.append(hashlib.sha256(provider.M.cpu().numpy().tobytes()).hexdigest())
        else:
            max_block_positions = max(max_block_positions, len(embeds))
            decode_positions += len(embeds)
        if provider.gain is not None and len(gain_trace) < 8:
            gain = provider.gain.reshape(-1, provider.M.numel())
            gain_trace.append({'step': provider.committed_steps, 'min': gain.amin(dim=1).tolist(),
                               'mean': gain.mean(dim=1).tolist(), 'max': gain.amax(dim=1).tolist()})

    hook = model.register_forward_pre_hook(check_slots)
    try:
        result = generate(request, model, provider, sink, cancel=lambda: time.monotonic() >= deadline)
    finally:
        hook.remove()
        sink.close()
    verdict = audit_run(path, sources, expected_model_sources=model_members)
    if result.execution != 'completed' or result.termination_reason not in ('eos', 'budget'):
        raise ValueError(f'{arm}/{item["qid"]}: stopped at {result.termination_reason}')
    if not all((verdict.source_integrity, verdict.argmax_coverage, verdict.argmax_correctness)):
        raise ValueError(f'{arm}/{item["qid"]}: T0/provenance failed: {verdict.reasons}')
    stats = result.stats
    metrics = stats['acceptance_metrics']
    expected_steps = [0, 1]
    for trace in stats['trace'][:-1]:
        expected_steps.append(expected_steps[-1] + len(trace['committed_tokens']))
    if (steps_at_forward != expected_steps[:1 + metrics['C']] or max_block_positions > 30
            or provider.committed_steps != len(result.committed)):
        raise ValueError(f'{arm}/{item["qid"]}: commit or verification schedule differs')
    check_covariance(provider)
    row = {'qid': item['qid'], 'category': item['category'], 'arm': arm,
            'split': 'confirm' if config['phase'] == 'confirm' else 'dev',
            **{k: metrics[k] for k in ('A', 'C', 'S')}, 'N': len(result.committed),
            'tokens': list(result.committed), 'raw': path.name, 'initial_level_sha256': prefill_levels[0],
            'initialization': provider.initialization,
            'forwards': len(steps_at_forward), 'max_block_positions': max_block_positions,
            'prefill_positions': len(request.prompt.input_ids) + 2, 'decode_positions': decode_positions,
            'state_updates': provider.committed_steps,
            'termination': result.termination_reason, 't0': True, 'early_gains': gain_trace}
    if config.get('round_probe_audit'):
        row['multi_commit_rounds_with_next_probe'] = sum(len(trace['committed_tokens']) > 1
                                                        for trace in stats['trace'][:-1])
        row['before_first_group_probe_sha256'] = earlier_probe_hashes
        row['first_multi_commit_probe'] = first_group_probe
    if prefill_norm_probe is not None:
        row['prefill_norm_probe'] = prefill_norm_probe
    if direction_probes:
        row['direction_probes'] = direction_probes
    return row


def run(args):
    started = time.monotonic()
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or 'RTX 5090 D v2' not in torch.cuda.get_device_name():
        raise RuntimeError('office RTX 5090 D v2 with CUDA is required')
    free, total = torch.cuda.mem_get_info()
    if free < 12 * 1024**3:
        raise RuntimeError(f'CUDA has only {free} free bytes before load')
    args.output.mkdir(exist_ok=False)
    try:
        smi = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,uuid,memory.total,memory.used,utilization.gpu,driver_version',
             '--format=csv'], text=True)
        processes = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_gpu_memory',
                                    '--format=csv'], capture_output=True, text=True, check=False)
        write_json(args.output / 'device.json', {'gpu': smi, 'compute_app_query': processes.stdout,
                   'compute_query_error': processes.stderr, 'free_bytes': free, 'total_bytes': total,
                   'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'transformers': transformers_version})
        source_members = read_json(args.source_manifest)
        model_members = read_json(args.model_manifest)
        verify_files(Path.cwd(), source_members)
        verify_model_files(args.model, model_members)
        prompts = read_json(args.inputs)['dev']
        if args.phase == 'pilot':
            prompts = prompts[:2]
        model = HFCausalLM(args.model, torch_dtype='bfloat16', attn_implementation='eager', device_map='cuda:0')
        try:
            _run_loaded(args, model, prompts, model_members, started)
        finally:
            model.close()
        verify_model_files(args.model, model_members)
        verify_files(Path.cwd(), source_members)
        rows = [json.loads(line) for line in (args.output / 'rows.jsonl').read_text(encoding='utf-8').splitlines()]
        names = list(read_json(args.output / 'arms.json'))
        if {(row['arm'], row['qid']) for row in rows} != {(arm, item['qid']) for arm in names for item in prompts}:
            raise ValueError('incomplete pairing')
        write_json(args.output / 'summary.json', {'complete': True, 'elapsed_seconds': time.monotonic() - started,
                   'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
                   'arms': {arm: pooled([row for row in rows if row['arm'] == arm]) for arm in names}})
    except BaseException as error:
        write_json(args.output / 'failure.json', {'type': type(error).__name__, 'error': str(error)})
        raise


def _run_loaded(args, model, prompts, model_members, started):
    if model.device.type != 'cuda' or model.dtype != torch.bfloat16:
        raise ValueError('expected actual CUDA BF16 model')
    model_info = model.describe()
    eos = model.hf.generation_config.eos_token_id
    if eos is None:
        raise ValueError('local model must have EOS ids')
    config = {'phase': args.phase, 'budget': 24 if args.phase == 'pilot' else 64, 'eos': eos if isinstance(eos, list) else [eos],
              'seed': 20261129, 'timeout': args.timeout, 'qids': [item['qid'] for item in prompts], 'commit': args.commit}
    arms = freeze_arms(model.embedding_table) if args.phase == 'pilot' else read_json(args.arms)
    if args.phase == 'warmup':
        spec = arms[args.warmup_arm]
        arms = {'mean': spec, 'ordered': {**spec, 'm_only': {**spec['m_only'], 'initialization': 'ordered_prompt'}}}
    if any(spec.get('m_only', {}).get('round_weighting') == 'last' for spec in arms.values()):
        config['round_probe_audit'] = True
    if any(spec.get('m_only', {}).get('probe_norm') == 'prompt_median' for spec in arms.values()):
        config['norm_probe_audit'] = True
    if any(spec.get('m_only', {}).get('probe_direction') == 'last_visible' for spec in arms.values()):
        config['direction_probe_audit'] = True
    write_json(args.output / 'config.json', config)
    write_json(args.output / 'arms.json', arms)
    sources = {'code': file_hash(args.source_manifest), 'inputs': file_hash(args.inputs),
               'model': file_hash(args.model_manifest), 'config': file_hash(args.output / 'config.json'),
               'arms': file_hash(args.output / 'arms.json')}
    write_json(args.output / 'sources.json', sources)
    write_json(args.output / 'model.json', model_info)
    names = list(arms)
    deadline = started + args.timeout
    with (args.output / 'rows.jsonl').open('x', encoding='utf-8', buffering=1) as stream:
        for i, item in enumerate(prompts):
            initial_levels = {}
            for arm in names[i % len(names):] + names[:i % len(names)]:
                if time.monotonic() >= deadline:
                    raise TimeoutError('CUDA stage budget exhausted')
                row = run_prompt(model, arm, arms[arm], item, args.output, config, sources,
                                 model_members, model_info, deadline)
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                print({k: row[k] for k in ('qid', 'arm', 'A', 'C', 'S', 'N')}, flush=True)
                first_level = initial_levels.setdefault(row['initialization'], row['initial_level_sha256'])
                if first_level != row['initial_level_sha256']:
                    raise ValueError(f'levels differ within the same initialization for {item["qid"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='phase', required=True)
    prep = commands.add_parser('prepare')
    for field in ('model', 'dolly', 'prior', 'output'):
        prep.add_argument(f'--{field}', type=Path, required=True)
    for phase in ('pilot', 'dev', 'warmup', 'confirm'):
        command = commands.add_parser(phase)
        for field in ('model', 'model-manifest', 'source-manifest', 'inputs', 'output'):
            command.add_argument(f'--{field}', type=Path, required=True)
        command.add_argument('--commit', required=True)
        command.add_argument('--timeout', type=int, required=True)
        if phase != 'pilot':
            command.add_argument('--arms', type=Path, required=True)
        if phase == 'warmup':
            command.add_argument('--warmup-arm', choices=('E0', 'EK', 'H1', 'HK'), required=True)
    args = parser.parse_args()
    if args.phase == 'prepare':
        freeze_inputs(args.model, args.dolly, args.prior, args.output)
    else:
        run(args)


if __name__ == '__main__':
    main()
