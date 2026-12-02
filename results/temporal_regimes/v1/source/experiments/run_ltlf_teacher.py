"""Prepare, train, replay-audit and report the first LTLf transformer teacher."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from ltlf_teacher import Teacher, dataset, tasks, labels, trace_key, metrics, predict, state_hash

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path('C:/Users/kevin/gpi-experiment-work/ltlf_teacher_v1')


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def save(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def prepare(out, steps):
    out.mkdir(parents=True, exist_ok=False)
    names = ['experiments/ltlf_teacher.py', 'experiments/run_ltlf_teacher.py',
             'experiments/LTLF_TEACHER.md', 'src/persistent_symbolic/ltlf.py',
             'tests/test_ltlf.py', 'tests/test_ltlf_teacher.py',
             'research/ntst_colearn/LTLF_SPECIFICATION_V1.md']
    protocol = dict(status='Exploratory teacher pilot; no symbolic transfer yet', seeds=[1, 2, 3],
                    sample_seed=20401004, probabilities=[.15, .15, .08, .5, .5],
                    splits={'train': [8192, 4, 16], 'validation': [2048, 4, 16],
                            'test': [2048, 4, 16], 'longer': [2048, 24, 32]},
                    tasks={name: f.to_data() for name, f in tasks()},
                    model=dict(width=64, heads=4, layers=2, ff=128),
                    arms={'transformer': True, 'no_position': False},
                    training=dict(steps=steps, batch=128, lr=.001, weight_decay=.0001,
                                  validation_every=100, gradient_clip=1., dropout=0.),
                    loss='BCEWithLogitsLoss; per-task positive weight = training negatives / positives',
                    selection='Minimum macro balanced validation error; ties validation weighted BCE, then earlier step. Fixed zero-logit decision threshold.',
                    data='Five Boolean event channels; p/q/r relevant, d/e nuisance. Independent Bernoulli steps, uniformly sampled lengths before rejection. Reject palindromes and repeated forward/reverse semantic trace keys across all splits. Pair partners never cross splits. Class prevalence is reported.',
                    pairing='Each even/odd row pair contains exactly the same observations in reverse order. Same parameter initialization and minibatch index schedule across arms within each seed.',
                    boundary='Training functions receive train/validation tensors only. Held-out scores computed only after all selected checkpoints and checkpoint hashes are sealed.',
                    inference='Bidirectional self-attention and masked mean pooling classify completed episodes. Offline teacher, not a causal online policy. Sinusoidal positions; no learned table length cutoff. Padding excluded as keys and from pooling.',
                    primary='Test macro balanced error and error restricted to pair/task labels changed by reversal. Longer-trace performance is a separately reported extrapolation probe, not used for selection.',
                    scope='Eight fixed supervised tasks; one synthetic sampling family, three parameter seeds. No hidden-predicate discovery, unseen-task generalization, symbolic extraction, robot policy or co-learning claim. No duration-rescaling or independent world test.',
                    recovery='Atomic latest model/optimizer/minibatch-RNG checkpoints every 100 steps; resume incomplete arms with unchanged source/protocol. No automatic test-based tuning.',
                    versions=dict(torch=torch.__version__, numpy=np.__version__),
                    source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names})
    for name in names:
        target = out/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, target)
    write(out/'protocol.json', protocol)
    (out/'protocol.sha256').write_text(hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest())
    print('Prepared ' + str(out), flush=True)


def check(out):
    p = json.loads((out/'protocol.json').read_text())
    assert hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest() == (out/'protocol.sha256').read_text()
    for name, digest in p['source_sha256'].items():
        assert hashlib.sha256((out/'source'/name).read_bytes()).hexdigest() == digest
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, 'Working source changed: ' + name
    return p


def as_tensors(split, device):
    return dict(x=torch.tensor(split['x'], dtype=torch.float32, device=device),
                lengths=torch.tensor(split['lengths'], device=device),
                y=torch.tensor(split['y'], dtype=torch.float32, device=device))


def fit(folder, p, seed, positional, train, validation, device):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = Teacher(positional=positional, **p['model']).to(device)
    initial_hash = state_hash(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=p['training']['lr'],
                                 weight_decay=p['training']['weight_decay'])
    positive = train['y'].sum(dim=0)
    weight = (len(train['y']) - positive) / positive
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    rng = np.random.default_rng(7000 + seed)
    best, history, start, previous_seconds = None, [], 0, 0.
    if (folder/'latest.pt').exists():
        previous = torch.load(folder/'latest.pt', map_location='cpu', weights_only=False)
        assert previous['initial_hash'] == initial_hash
        model.load_state_dict(previous['model'])
        optimizer.load_state_dict(previous['optimizer'])
        rng.bit_generator.state = previous['minibatch_rng']
        start, best, history = previous['step'], previous['best'], previous['history']
        previous_seconds = previous['seconds']
    tick = time.perf_counter()
    for step in range(start + 1, p['training']['steps'] + 1):
        model.train()
        indices = torch.tensor(rng.integers(len(train['x']), size=p['training']['batch']), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(train['x'][indices], train['lengths'][indices]), train['y'][indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p['training']['gradient_clip'])
        optimizer.step()
        if step % p['training']['validation_every'] == 0 or step == p['training']['steps']:
            logits = predict(model, validation['x'], validation['lengths'])
            scores = metrics(logits, validation['y'].cpu().numpy().astype(bool))
            with torch.no_grad():
                val_loss = float(loss_fn(torch.tensor(logits, device=device), validation['y']))
            key = (scores['balanced_error'], val_loss, step)
            history.append(dict(step=step, train_batch_loss=float(loss.detach()),
                                validation_balanced_error=key[0], validation_loss=val_loss))
            if best is None or key < tuple(best):
                best = key
                save(folder/'best.pt', dict(model=model.state_dict(), step=step,
                     selection=best, initial_hash=initial_hash, positional=positional))
            elapsed = previous_seconds + time.perf_counter() - tick
            save(folder/'latest.pt', dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 step=step, best=best, history=history, initial_hash=initial_hash,
                 minibatch_rng=rng.bit_generator.state, seconds=elapsed))
            write(folder/'history.json', history)
            print(json.dumps(dict(seed=seed, positional=positional, step=step,
                  validation_balanced_error=round(key[0], 5), seconds=round(elapsed, 1))), flush=True)
    done = dict(complete=True, seed=seed, positional=positional, initial_hash=initial_hash,
                selected_step=best[2], validation_balanced_error=best[0],
                parameters=sum(v.numel() for v in model.parameters()),
                seconds=previous_seconds + time.perf_counter() - tick)
    write(folder/'completed.json', done)
    return done


def run(out):
    p = check(out)
    if (out/'completed.json').exists():
        raise RuntimeError('Run already complete; use --report or a fresh output')
    device = setup()
    if not (out/'dataset.npz').exists():
        data = dataset(p['sample_seed'], p['splits'], p['probabilities'])
        np.savez_compressed(out/'dataset.npz', **{f'{s}_{k}':v for s,d in data.items() for k,v in d.items()})
        (out/'dataset.sha256').write_text(hashlib.sha256((out/'dataset.npz').read_bytes()).hexdigest())
    assert hashlib.sha256((out/'dataset.npz').read_bytes()).hexdigest() == (out/'dataset.sha256').read_text()
    with np.load(out/'dataset.npz') as data:
        learning = {s: as_tensors({k:data[f'{s}_{k}'] for k in ('x','lengths','y')}, device)
                    for s in ('train', 'validation')}
    done = []
    for seed in p['seeds']:
        initial_hash = None
        for arm, positional in p['arms'].items():
            folder = out/f'seed_{seed}_{arm}'
            if (folder/'completed.json').exists():
                item = json.loads((folder/'completed.json').read_text())
            else:
                item = fit(folder, p, seed, positional, learning['train'], learning['validation'], device)
            if initial_hash is None:
                initial_hash = item['initial_hash']
            assert item['initial_hash'] == initial_hash
            done.append(item)
            write(out/'status.json', dict(runs=done))
    check(out)
    write(out/'selected_checkpoints.json', {f'{f.parent.name}/{f.name}':hashlib.sha256(f.read_bytes()).hexdigest()
          for f in sorted(out.glob('seed_*/best.pt'))})
    write(out/'completed.json', dict(complete=True, device=device, runs=done,
          seconds=sum(d['seconds'] for d in done), heldout_evaluated=False))


def report(out):
    p = check(out)
    completed = json.loads((out/'completed.json').read_text())
    assert completed['complete']
    for name, digest in json.loads((out/'selected_checkpoints.json').read_text()).items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((out/'dataset.npz').read_bytes()).hexdigest() == (out/'dataset.sha256').read_text()
    device = setup()
    # Rebuild the full frozen dataset and compare every saved array, including labels.
    rebuilt = dataset(p['sample_seed'], p['splits'], p['probabilities'])
    with np.load(out/'dataset.npz') as saved:
        for split, d in rebuilt.items():
            for key, value in d.items():
                np.testing.assert_array_equal(value, saved[f'{split}_{key}'])
    data = {name:as_tensors(d, device) for name,d in rebuilt.items()}
    rows, saved_logits = [], {}
    for seed in p['seeds']:
        for arm, positional in p['arms'].items():
            folder = out/f'seed_{seed}_{arm}'
            checkpoint = torch.load(folder/'best.pt', map_location='cpu', weights_only=False)
            model = Teacher(positional=positional, **p['model']).to(device)
            model.load_state_dict(checkpoint['model'])
            history = json.loads((folder/'history.json').read_text())
            selected = min(history, key=lambda h:(h['validation_balanced_error'],h['validation_loss'],h['step']))
            assert selected['step'] == checkpoint['step']
            for split, d in data.items():
                logits = predict(model, d['x'], d['lengths'])
                scores = metrics(logits, rebuilt[split]['y'])
                if split == 'validation':
                    assert abs(scores['balanced_error'] - checkpoint['selection'][0]) < 1e-12
                if not positional:
                    assert np.max(np.abs(logits[::2] - logits[1::2])) < 1e-5
                    assert abs(scores['order_pair_error'] - .5) < 1e-6
                saved_logits[f'seed_{seed}_{arm}_{split}'] = logits
                rows.append(dict(seed=seed, arm=arm, split=split, selected_step=checkpoint['step'], **scores))
    np.savez_compressed(out/'predictions.npz', **saved_logits)
    means = {}
    for arm in p['arms']:
        for split in p['splits']:
            entries = [r for r in rows if r['arm']==arm and r['split']==split]
            means[f'{arm}__{split}'] = {key:float(np.mean([r[key] for r in entries]))
                for key in ('error','balanced_error','order_pair_error','order_pair_both_correct')}
    summary = dict(protocol_sha256=(out/'protocol.sha256').read_text(),
                   audit=dict(passed=True, source_hashes=True, dataset_regenerated=True,
                              validation_selection_replayed=True, paired_initialization=True,
                              no_position_pair_invariance=True, models=6), rows=rows, means=means)
    write(out/'summary.json', summary)
    lines = ['# LTLf transformer teacher: first sequence pilot', '',
             'Three paired parameter seeds; eight fixed LTLf tasks; exact Boolean event inputs. '
             'Bidirectional attention classifies completed episodes. No symbolic extraction or COLearn run is claimed.', '',
             '| Model | Split | Raw error | Macro balanced error | Reversal-sensitive error | Both pair labels correct |',
             '|---|---|---:|---:|---:|---:|']
    for arm in p['arms']:
        for split in ('test','longer'):
            m=means[f'{arm}__{split}']
            lines.append(f"| {arm} | {split} | {m['error']:.2%} | {m['balanced_error']:.2%} | {m['order_pair_error']:.2%} | {m['order_pair_both_correct']:.2%} |")
    lines += ['', 'Training and ordinary test lengths are 4–16; longer-test lengths are 24–32. '
              'Balanced error averages each task\'s false-positive and false-negative rates, then tasks. '
              'Reversal-sensitive error uses only pair/task labels that change under reversal. '
              'An order-invariant predictor necessarily has 50% error on that paired subset.', '',
              '## Per-task ordinary-test results', '',
              '| Task | Test positive rate | Transformer balanced error | No-position balanced error |',
              '|---|---:|---:|---:|']
    for index,(task,_) in enumerate(tasks()):
        a=[r['per_task'][index] for r in rows if r['arm']=='transformer' and r['split']=='test']
        b=[r['per_task'][index] for r in rows if r['arm']=='no_position' and r['split']=='test']
        lines.append(f"| {task} | {a[0]['positive_rate']:.2%} | {np.mean([v['balanced_error'] for v in a]):.2%} | {np.mean([v['balanced_error'] for v in b]):.2%} |")
    lines += ['', '## Reproducibility and boundaries', '',
              'The protocol and source were frozen before data generation/training. Best checkpoints were '
              'selected on validation only and sealed before held-out evaluation. The audit regenerated '
              'every dataset array, replayed validation selection, verified hashes, and checked the '
              'no-position control\'s reversal invariance. All selected weights, optimizer recovery '
              'checkpoints, learning histories, exact formulas, lengths, labels and predictions are saved.', '',
              f"Total model-training time: {completed['seconds']:.1f} seconds. Each model has "
              f"{completed['runs'][0]['parameters']:,} trainable parameters. Device: {completed['device']}.", '',
              'One synthetic sampling family and three parameter seeds; task formulas are fixed and fully '
              'supervised. Inputs expose the Boolean propositions directly. Long sequences also change '
              'task prevalence, which is why per-task and balanced errors are retained. These results '
              'do not establish unseen-task transfer, learned predicate semantics, causal online control '
              'or robot performance. NTST extraction and COLearn remain separate next experiments.', '',
              '[Frozen protocol](protocol.json) | [Full metrics and audit](summary.json)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(dict(audit=summary['audit'],means=means), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--steps', type=int, default=1200)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output, args.steps)
    elif args.report:
        report(args.output)
    else:
        run(args.output)
