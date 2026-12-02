# LTLf transformer teacher: first sequence pilot

Three paired parameter seeds; eight fixed LTLf tasks; exact Boolean event inputs. Bidirectional attention classifies completed episodes. No symbolic extraction or COLearn run is claimed.

| Model | Split | Raw error | Macro balanced error | Reversal-sensitive error | Both pair labels correct |
|---|---|---:|---:|---:|---:|
| transformer | test | 0.03% | 0.04% | 0.09% | 99.81% |
| transformer | longer | 6.89% | 11.03% | 14.73% | 74.14% |
| no_position | test | 19.98% | 17.93% | 50.00% | 0.00% |
| no_position | longer | 26.29% | 28.30% | 50.00% | 0.00% |

Training and ordinary test lengths are 4–16; longer-test lengths are 24–32. Balanced error averages each task's false-positive and false-negative rates, then tasks. Reversal-sensitive error uses only pair/task labels that change under reversal. An order-invariant predictor necessarily has 50% error on that paired subset.

## Per-task ordinary-test results

| Task | Test positive rate | Transformer balanced error | No-position balanced error |
|---|---:|---:|---:|
| p_at_start | 15.43% | 0.00% | 30.15% |
| next_p | 13.96% | 0.00% | 32.67% |
| eventually_p | 75.78% | 0.00% | 0.00% |
| always_not_r | 45.90% | 0.00% | 0.00% |
| p_until_q | 17.04% | 0.14% | 31.47% |
| not_r_until_q | 60.99% | 0.04% | 15.15% |
| p_strictly_before_q | 43.36% | 0.09% | 14.11% |
| every_p_has_q_now_or_later | 58.06% | 0.04% | 19.86% |

## Reproducibility and boundaries

The protocol and source were frozen before data generation/training. Best checkpoints were selected on validation only and sealed before held-out evaluation. The audit regenerated every dataset array, replayed validation selection, verified hashes, and checked the no-position control's reversal invariance. All selected weights, optimizer recovery checkpoints, learning histories, exact formulas, lengths, labels and predictions are saved.

Total model-training time: 58.9 seconds. Each model has 67,976 trainable parameters. Device: cuda.

One synthetic sampling family and three parameter seeds; task formulas are fixed and fully supervised. Inputs expose the Boolean propositions directly. Long sequences also change task prevalence, which is why per-task and balanced errors are retained. These results do not establish unseen-task transfer, learned predicate semantics, causal online control or robot performance. NTST extraction and COLearn remain separate next experiments.

[Frozen protocol](protocol.json) | [Full metrics and audit](summary.json)
