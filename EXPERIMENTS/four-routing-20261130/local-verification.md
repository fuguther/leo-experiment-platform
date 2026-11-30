# Local verification receipt

Status: `LOCAL_IMPLEMENTATION_AND_REGRESSION_PASS / NOT_FORMAL_RUN`.

- Code commit under test: `4d567fda22a7bda5ae578efd942723db9d66419f`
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
1676 passed, 18 skipped in 281.79s (0:04:41)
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
212 passed in 13.19s
```

This suite covers the four operator families, native kernel training call chain,
checkpoint identity, AoI projection, exact cohort curves, native queue windows,
RFC 4737 reordering, decision counters, overhead schema, source mapping and cell
identity reuse. The C1 independent-review checks also pass 10/10; see
`criteria-c1-review.json` and `c1-independent-review-remediation.md`.

## C1 independent-review diagnostic

On the deterministic native four-node competing fixture:

```text
decisions                              72
off-diagonal candidate pairs           36
structural overlapping pairs            0
CF nonzero candidates                   0
PPO optimized gradient norm            >0
PPO central-critic gradient norm       >0
PPO local-critic gradient norm         0 (not optimized)
B2 gradient element participation      0.0027319448
CF-input gradient participation         0.0
B3 zero-dt repeated updates             6
labels built                           76
workload supervision valid             76
saturation supervision valid           76
busy-period externality valid           0
downstream resource unsupervised ratio  0.75
```

This is a local diagnostic negative result for B2 structural activation, not a
formal or general topology result. The machine-readable values are in
`c1-native-diagnostic-fixture.json`.

## Static and maintenance checks

```text
python3 -B -m compileall -q CODE
PASS

git diff --check
PASS

matrix-contract.json / criteria-round-2.json / criteria-c1-review.json JSON parse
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
