"""Exact finite-trace labels and a small offline transformer teacher."""
import hashlib
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from persistent_symbolic.ltlf import atom, make, evaluate

ATOMS = ('p', 'q', 'r', 'd', 'e')


def tasks():
    p, q, r = (atom(name) for name in ATOMS[:3])
    return [('p_at_start', p), ('next_p', make('X', p)), ('eventually_p', make('F', p)),
            ('always_not_r', make('G', make('not', r))),
            ('p_until_q', make('U', p, q)),
            ('not_r_until_q', make('U', make('not', r), q)),
            ('p_strictly_before_q', make('F', make('and', p, make('X', make('F', q))))),
            ('every_p_has_q_now_or_later', make('G', make('implies', p, make('F', q))))]


def labels(values):
    trace = [dict(zip(ATOMS, map(bool, row))) for row in values]
    return np.array([evaluate(f, trace) for _, f in tasks()], dtype=np.bool_)


def trace_key(values):
    a = values.astype(np.uint8).tobytes()
    b = values[::-1].astype(np.uint8).tobytes()
    return len(values), min(a, b)


def dataset(seed, splits, probabilities=(.15, .15, .08, .5, .5)):
    """Disjoint semantic traces; each pair is exactly forward/reversed observations."""
    seen = set()
    result = {}
    for split_index, (name, config) in enumerate(splits.items()):
        count, low, high = config
        if count % 2 or not 1 <= low <= high:
            raise ValueError('Even counts and valid nonempty lengths required')
        rng = np.random.default_rng(seed + 1000 * split_index)
        x = np.zeros((count, high, len(ATOMS)), dtype=np.bool_)
        lengths = np.zeros(count, dtype=np.int64)
        y = np.zeros((count, len(tasks())), dtype=np.bool_)
        index = 0
        attempts = 0
        while index < count:
            attempts += 1
            if attempts > count * 1000:
                raise RuntimeError('Cannot sample enough distinct trace pairs')
            length = int(rng.integers(low, high + 1))
            u = rng.random((length, len(ATOMS))) < probabilities
            key = trace_key(u)
            if key in seen or np.array_equal(u, u[::-1]):
                continue
            seen.add(key)
            for offset, values in enumerate((u, u[::-1])):
                x[index + offset, :length] = values
                lengths[index + offset] = length
                y[index + offset] = labels(values)
            index += 2
        result[name] = dict(x=x, lengths=lengths, y=y)
    return result


class Teacher(nn.Module):
    def __init__(self, positional=True, width=64, heads=4, layers=2, ff=128):
        super().__init__()
        self.positional = positional
        self.width = width
        self.input = nn.Linear(len(ATOMS), width)
        # Fresh constructors avoid identical cloned-layer initializations.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, ff, dropout=0., activation='gelu',
                                       batch_first=True, norm_first=True)
            for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, len(tasks()))

    def encode(self, x, lengths):
        if x.ndim != 3 or x.shape[2] != len(ATOMS) or lengths.shape != (len(x),):
            raise ValueError('Expected [batch,time,5] observations and [batch] lengths')
        if torch.any(lengths < 1) or torch.any(lengths > x.shape[1]):
            raise ValueError('Lengths must address nonempty real traces')
        pad = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths[:, None]
        h = self.input(x.masked_fill(pad[..., None], 0))
        if self.positional:
            position = torch.arange(x.shape[1], device=x.device, dtype=h.dtype)[:, None]
            frequencies = torch.exp(torch.arange(0, self.width, 2, device=x.device,
                                                dtype=h.dtype) * (-math.log(10000.) / self.width))
            pe = torch.zeros((x.shape[1], self.width), device=x.device, dtype=h.dtype)
            pe[:, 0::2] = torch.sin(position * frequencies)
            pe[:, 1::2] = torch.cos(position * frequencies)
            h = h + pe
        for block in self.blocks:
            h = block(h, src_key_padding_mask=pad)
        return self.norm(h).masked_fill(pad[..., None], 0)

    def forward(self, x, lengths):
        h = self.encode(x, lengths)
        return self.output(h.sum(dim=1) / lengths[:, None])


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def metrics(logits, y):
    prediction = logits > 0
    errors = prediction != y
    per_task = []
    for j, (name, _) in enumerate(tasks()):
        positives, negatives = y[:, j], ~y[:, j]
        if not positives.any() or not negatives.any():
            raise ValueError('Both label classes are needed for balanced error')
        fpr = float(prediction[negatives, j].mean())
        fnr = float((~prediction[positives, j]).mean())
        per_task.append(dict(task=name, positive_rate=float(positives.mean()),
                             error=float(errors[:, j].mean()), balanced_error=(fpr + fnr) / 2))
    changed = y[::2] != y[1::2]
    pair_errors = (errors[::2].astype(float) + errors[1::2]) / 2
    both = (~errors[::2]) & (~errors[1::2])
    return dict(error=float(errors.mean()),
                balanced_error=float(np.mean([r['balanced_error'] for r in per_task])),
                order_changed_labels=int(changed.sum()),
                order_pair_error=float(pair_errors[changed].mean()) if changed.any() else None,
                order_pair_both_correct=float(both[changed].mean()) if changed.any() else None,
                per_task=per_task)


@torch.no_grad()
def predict(model, x, lengths, batch=256):
    model.eval()
    return np.concatenate([model(x[i:i+batch], lengths[i:i+batch]).cpu().numpy()
                           for i in range(0, len(x), batch)])
