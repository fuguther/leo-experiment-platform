# Local verification receipt

Status: `LOCAL_IMPLEMENTATION_AND_REGRESSION_PASS / NOT_FORMAL_RUN`.

- Code commit under test: `9dc5afb094ff94deb71d40d34ea5a1e91362b267`
- Branch: `feat/four-routing-contract-20261130`
- Host: local macOS development host, CPU-only PyTorch environment
- Date: 2026-11-30
- Earlier local receipts in this file were development evidence only and are
  superseded by the exact-tree results below.

## Final full regression

Command:

```bash
PYTHONPATH=. /private/tmp/leo-four-routing-venv313/bin/python -m pytest \
  CODE/tests CODE/leo_sim/tests CODE/scripts/tests CODE/scripts/remote/tests \
  -q -rs --disable-warnings --maxfail=20
```

Observed result:

```text
1668 passed, 18 skipped in 572.27s (0:09:32)
```

The skips are host-capability gates only: TensorFlow/VM checkpoint inference,
PRIMAL CVaR TensorFlow tests, and one historical `CODE/Results` index test.
No four-routing CPU test was skipped in the dedicated torch lane.

## Final four-routing and matrix regression

Command:

```bash
PYTHONPATH=. /private/tmp/leo-four-routing-venv313/bin/python -m pytest \
  CODE/leo_sim/tests/test_four_routing_*.py \
  CODE/scripts/tests/test_eight_routing_matrix.py \
  CODE/scripts/tests/test_cohort_metrics.py \
  CODE/leo_sim/tests/test_matrix_contract.py \
  -q -rs --disable-warnings --maxfail=20
```

Observed result:

```text
173 passed in 24.42s
```

This suite covers the four operator families, native kernel training call chain,
checkpoint identity, AoI projection, exact cohort curves, native queue windows,
RFC 4737 reordering, decision counters, overhead schema, source mapping and cell
identity reuse.

## Static and maintenance checks

```text
python3 -B -m compileall -q CODE
PASS

git diff --check
PASS

matrix-contract.json / criteria-round-2.json JSON parse
PASS

python3 -B CODE/scripts/maintenance_check.py
errors: 0
warnings: 1 (external backup media and dependency lock not checked)
```

`python -m CODE.scripts.eight_routing_matrix --describe` reports the frozen
104 test tasks, 36 validation tasks, 12 training tasks and one C3 predictor-only
warmstart task.

## Scope boundary

This receipt proves local implementation and deterministic regression at the
named commit. It does not prove VM native competition behavior, checkpoint
quality, convergence, a performance ranking, paired-critic calibration, or
formal research eligibility. TensorFlow/VM-only tests remain host-skipped.
The canonical `FORMAL_RUN` entry remains blocked by the existing T1
release-runner migration; no result in this checkout is labelled as formal.
