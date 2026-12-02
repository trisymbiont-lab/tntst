# TNTST: Temporal Neural-to-Symbolic Transfer

Read temporal rules back out of a trained transformer as exact logic formulas, using only the transformer's own predictions.

Research notes: <https://trisymbiont-lab.github.io/notes/tntst.html>

Three small transformers are trained to decide eight rules in linear temporal logic over finite traces (LTLf). For each task, TNTST searches a catalog of 52,356 small formulas and fits them to the frozen transformer's predictions on fresh traces. The true labels are never used to fit or select a formula.

| Predictor | Balanced error, 4–16 steps | Balanced error, 24–32 steps |
|---|---:|---:|
| Frozen transformer teacher | 0.032% | 10.932% |
| TNTST formula, fitted to the teacher | 0.000% | 0.000% |
| Formula fitted directly to true labels | 0.000% | 0.000% |

All three teachers yield the same eight formulas, which match the target rules. The catalog contains the target structures, so this is formula identification within a small grammar, not open-ended logic discovery. See the notes for the full scope.

## Layout

| Path | What it is |
|---|---|
| `src/persistent_symbolic/` | LTLf formulas, exact evaluation and rewriting |
| `experiments/ltlf_teacher.py`, `run_ltlf_teacher.py` | The transformer teachers: data, model, training |
| `experiments/temporal_regimes.py`, `run_temporal_regimes.py` | The formula catalog, TNTST transfer and the TCOlearn co-learning variant |
| `experiments/*.md` | Protocols for both runs |
| `results/ltlf_teacher/v1/` | The teacher run that the transfer experiment starts from |
| `results/temporal_regimes/v1/` | The saved experiment: protocol, input teachers, datasets, selected formulas, round states, metrics and predictions. Start with `FINDINGS.md` |
| `tests/` | Unit and conformance tests |

## Run it

Python 3.11. Install PyTorch for your platform from <https://pytorch.org>, then:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py"

# 1. Train the three teachers (a few minutes on one GPU)
python experiments/run_ltlf_teacher.py --prepare
python experiments/run_ltlf_teacher.py
python experiments/run_ltlf_teacher.py --report

# 2. Transfer to logic. prepare reads the teachers from results/ltlf_teacher/v1
python experiments/run_temporal_regimes.py --prepare
python experiments/run_temporal_regimes.py
python experiments/run_temporal_regimes.py --report
```

New runs are written under `runs/`, so they never overwrite the saved results. To start the transfer from teachers you trained yourself, copy `runs/ltlf_teacher_v1` to `results/ltlf_teacher/v1`.

**Reproduction check (December 2026):** in a clean copy of this repository, retraining the teachers from scratch gave weights identical to the saved teachers for all three seeds. Rerunning the transfer reproduced the saved metrics. This was on the original machine: Windows, one RTX 3090, PyTorch 2.5.1 with CUDA 12.1. Other hardware or library versions may change the trained teachers slightly.

`results/temporal_regimes/v1/source/` and `analysis/` are hash-checked snapshots of the code exactly as it ran. They still contain the original machine's folder paths.

## License

MIT. See [LICENSE](LICENSE).
