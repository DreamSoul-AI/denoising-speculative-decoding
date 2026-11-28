"""Serial 4B then 8B input-coordinate arms. Writes one row as soon as a prompt finishes."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('MKL_NUM_THREADS', '8')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch

torch.set_num_threads(8)

from spec_mtp.structure.algorithm.counts import prompt_tau
from spec_mtp.structure.algorithm.decode.loop import SpecDecoder, ar_generate
from spec_mtp.structure.algorithm.mask import build_mask_provider
from spec_mtp.structure.algorithm.mask.input_coordinate import fit_input_alignment
from spec_mtp.structure.data.prompts import render
from spec_mtp.structure.model.hf_causal import HFCausalLM, sync_device
from studies.input_coordinate_direct.structure import protocol
from studies.input_coordinate_direct.structure.protocol import (
    LAMBDA_UNTIED, MAX_PROMPT_LEN, MODELS, eval_cfg, spec,
)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / '.tmp' / protocol.PROTOCOL_ID


def _sha_file(path):
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def _status(**fields):
    current = {}
    path = OUT / 'status.json'
    if path.exists():
        current = json.loads(path.read_text(encoding='utf-8'))
    current.update(fields, pid=os.getpid(), updated_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    _write(path, current)


def _prompts(tokenizer):
    from datasets import load_dataset
    data = load_dataset('databricks/databricks-dolly-15k', split='train')
    picked = []
    for index, item in enumerate(data):
        if item['category'] != protocol.CATEGORY:
            continue
        text = item['instruction']
        if item.get('context'):
            text = f"{item['context']}\n\n{text}"
        ids = render(tokenizer, text, True, {'enable_thinking': False})
        if index in protocol.SKIP_SOURCE or int(ids.shape[1]) > MAX_PROMPT_LEN:
            continue
        picked.append({
            'source_index': index,
            'question_id': len(picked),
            'category': protocol.CATEGORY,
            'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
            'input_ids': ids,
        })
        if len(picked) >= protocol.PROMPT_COUNT:
            break
    if len(picked) < protocol.PROMPT_COUNT:
        raise RuntimeError(f'only {len(picked)} prompts fit the frozen length')
    return picked


def _first_diff(left, right):
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    if len(left) != len(right):
        return limit
    return None


def _audit(stats):
    reasons = []
    argmax = stats.get('verification_argmax_audit') or {}
    if argmax.get('passed') is not True:
        reasons.append('argmax')
    for trace in stats['trace']:
        observed = trace['output_hidden']['observed_block_rows']
        if trace['stopped']:
            if observed != []:
                reasons.append('eos_observed')
        elif observed != [0] + list(trace['accepted_nodes']):
            reasons.append('accepted_rows')
        if not trace['stopped']:
            expected = trace['root_position'] + 1 + len(trace['accepted_nodes'])
            if trace['cache_after'] != expected:
                reasons.append('cache')
    return reasons


def _alignment(model, tied):
    if tied:
        return None
    output_weight = model.hf.get_output_embeddings().weight.detach().to(device='cpu', dtype=torch.float32)
    input_weight = model.embedding_table.detach().to(device='cpu', dtype=torch.float32)
    matrix = fit_input_alignment(output_weight, input_weight, LAMBDA_UNTIED)
    return matrix


def _run_model(entry):
    name, path, expect_tied = entry['name'], entry['path'], entry['expect_tied']
    _status(state='loading', model=name, arm=None, rows_written=0)
    model = HFCausalLM(path, local_files_only=True, torch_dtype='bfloat16', attn_implementation='eager')
    model.hf.to('cuda')
    model.hf.eval()
    tied = bool(model.tied_embeddings)
    decision = {
        'model': name, 'path': path, 'config_tie_word_embeddings': bool(model.config.tie_word_embeddings),
        'data_ptr_tied': tied, 'expect_tied': expect_tied,
        'rule': 'same data_ptr => A=I and lambda inactive; different data_ptr => fp32 solve with lambda 1e-5',
    }
    if tied != expect_tied:
        decision['action'] = 'skipped'
        decision['reason'] = 'pointer check disagreed with the frozen expectation'
        _write(OUT / f'{name}-tie.json', decision)
        _status(state='skipped', model=name, reason=decision['reason'])
        model.close()
        return
    alignment = _alignment(model, tied)
    decision['action'] = 'run'
    decision['lambda'] = None if tied else LAMBDA_UNTIED
    decision['alignment'] = 'I' if tied else 'fp32-solve'
    _write(OUT / f'{name}-tie.json', decision)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = _prompts(tokenizer)
    manifest = [{k: v for k, v in row.items() if k != 'input_ids'} | {'length': int(row['input_ids'].shape[1])}
                for row in prompts]
    ident = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    _write(OUT / f'{name}-inputs.json', {'sha256': ident, 'prompts': manifest})
    eos = {int(tokenizer.eos_token_id)}
    extra = getattr(model.hf.generation_config, 'eos_token_id', None)
    if isinstance(extra, int):
        eos.add(extra)
    elif isinstance(extra, (list, tuple)):
        eos.update(int(item) for item in extra)
    rows_path = OUT / f'{name}-rows.jsonl'
    ar_by_prompt = {}
    for kind in ('order0', 'difference', 'holt', 'kalman'):
        arm_spec = spec(kind, tied, None if tied else alignment)
        provider = build_mask_provider(arm_spec, model.embedding_table)
        if tied:
            if not torch.equal(provider.alignment, torch.eye(provider.alignment.shape[0])):
                raise RuntimeError('tied model did not receive A=I')
        else:
            if provider.lam != LAMBDA_UNTIED or not torch.allclose(provider.alignment.cpu(), alignment):
                raise RuntimeError('untied alignment was not the frozen solve')
        decoder = SpecDecoder(model, arm_spec, eval_cfg(), eos_ids=eos, mask_policy=provider)
        for item in prompts:
            _status(state='running', model=name, arm=kind, prompt=item['question_id'])
            prompt_ids = item['input_ids'].to('cuda')
            if item['question_id'] not in ar_by_prompt:
                ar_output, _ar_stats = ar_generate(model, prompt_ids, eval_cfg(), eos_ids=eos)
                ar_by_prompt[item['question_id']] = ar_output[0, prompt_ids.shape[1]:].tolist()
            sync_device('cuda')
            started = time.perf_counter()
            _output, stats = decoder.generate(prompt_ids)
            sync_device('cuda')
            elapsed = time.perf_counter() - started
            reasons = _audit(stats)
            committed = int(stats['committed'])
            calls = int(stats['decode_calls'])
            spec_new = _output[0, prompt_ids.shape[1]:].tolist()
            ar_new = ar_by_prompt[item['question_id']]
            first_diff = _first_diff(spec_new, ar_new)
            if first_diff is not None:
                reasons.append('ar_first_diff')
            row = {
                'protocol': protocol.PROTOCOL_ID, 'model': name, 'arm': kind, 'prompt': item['question_id'],
                'source_index': item['source_index'], 'text_sha256': item['text_sha256'],
                'committed': committed, 'decode_calls': calls, 'accepted': int(stats['accepted']),
                'tau_prompt': prompt_tau(committed, calls),
                'elapsed_seconds': elapsed,
                'throughput_committed_per_second': (committed / elapsed) if elapsed > 0 else None,
                'termination': stats.get('termination_reason'),
                'argmax_passed': (stats.get('verification_argmax_audit') or {}).get('passed'),
                'spec_new_len': len(spec_new), 'ar_new_len': len(ar_new), 'first_diff': first_diff,
                'audit_reasons': reasons,
                'include_in_tau': not reasons and calls > 0,
            }
            with rows_path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                handle.flush()
            _status(state='running', model=name, arm=kind, prompt=item['question_id'], last_audit=reasons)
    model.close()
    torch.cuda.empty_cache()


def main():
    global OUT
    if len(sys.argv) > 1 and sys.argv[1] == 'replicate':
        protocol.activate_replicate()
        OUT = ROOT / '.tmp' / protocol.PROTOCOL_ID
    elif len(sys.argv) > 1 and sys.argv[1] == 'aligned':
        protocol.activate_aligned()
        OUT = ROOT / '.tmp' / protocol.PROTOCOL_ID
    elif len(sys.argv) > 1 and sys.argv[1] == 'closed_qa':
        protocol.activate_closed_qa()
        OUT = ROOT / '.tmp' / protocol.PROTOCOL_ID
    elif len(sys.argv) > 2 and sys.argv[1] == 'category':
        protocol.activate_category(sys.argv[2])
        OUT = ROOT / '.tmp' / protocol.PROTOCOL_ID
    elif len(sys.argv) > 3 and sys.argv[1] == 'later':
        protocol.activate_later(sys.argv[2], sys.argv[3])
        OUT = ROOT / '.tmp' / protocol.PROTOCOL_ID
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / 'run.log', 'a', encoding='utf-8', buffering=1)
    sys.stdout = log
    sys.stderr = log
    lock = OUT / 'LOCK.json'
    if lock.exists():
        old = json.loads(lock.read_text(encoding='utf-8'))
        raise SystemExit(f'lock already present: {old}')
    _write(lock, {'pid': os.getpid(), 'protocol': protocol.PROTOCOL_ID, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
    files = [
        'src/spec_mtp/structure/algorithm/mask/input_coordinate.py',
        'src/spec_mtp/structure/algorithm/mask/factory.py',
        'src/spec_mtp/structure/algorithm/decode/loop.py',
        'studies/input_coordinate_direct/structure/protocol.py',
        'studies/input_coordinate_direct/flow/execute/run.py',
    ]
    _write(OUT / 'identity.json', {
        'protocol': protocol.PROTOCOL_ID,
        'head': 'aaa6e2a7ae09b2376f8c4251029607621d782bb0',
        'worktree': 'uncommitted',
        'files': {item: _sha_file(ROOT / item) for item in files},
        'kalman': 'per-dimension shared second-order state-space filter with one shared 2x2 Joseph covariance',
        'not': 'not a general Kalman filter and not a covariance transformed through A',
    })
    try:
        for entry in MODELS:
            _run_model(entry)
        _status(state='complete', model=None, arm=None)
        if lock.exists():
            lock.unlink()
    except BaseException as exc:
        _write(OUT / 'failure.json', {'error': f'{type(exc).__name__}: {exc}'})
        _status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    main()
