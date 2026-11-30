# Local verification receipt

Status: `LOCAL_OPERATOR_ACCEPTANCE_PASS / NOT FORMAL_RUN`.

- Code commit under test: `98a1038266565852007b02cbdd4dbeea0b91602e`
- Branch: `feat/four-routing-contract-20261130`
- Host: local macOS development host, CPU-only PyTorch environment
- Date: 2026-11-30

## Full local regression

Command:

```bash
PYTHONPATH=. /private/tmp/leo-four-routing-venv313/bin/python -m pytest \
  CODE/tests CODE/leo_sim/tests CODE/scripts/tests CODE/scripts/remote/tests \
  -q -rs --disable-warnings --maxfail=20
```

Observed result:

```text
1623 passed, 18 skipped in 570.33s (0:09:30)
```

The skips are host-capability/environment gates only: TensorFlow/VM
checkpoint-inference tests, PRIMAL CVaR TensorFlow tests, and one historical
`CODE/Results` index test. No four-routing CPU test was skipped.

## Four-routing exact-head tests

Command:

```bash
PYTHONPATH=. /private/tmp/leo-four-routing-venv313/bin/python -m pytest \
  CODE/leo_sim/tests/test_four_routing_c1_contract.py \
  CODE/leo_sim/tests/test_four_routing_c2_contract.py \
  CODE/leo_sim/tests/test_four_routing_c3_contract.py \
  CODE/leo_sim/tests/test_four_routing_c4_contract.py \
  CODE/leo_sim/tests/test_four_routing_common_contract.py \
  CODE/leo_sim/tests/test_four_routing_integration.py \
  -q -rs --disable-warnings
```

Observed result:

```text
89 passed in 8.03s
```

Matrix scheduler regression:

```text
11 passed in 14.93s
```

Compilation:

```text
python3 -B -m compileall -q CODE
PASS
```

Maintenance check:

```text
errors: 0
warnings: 1
warning: external backup media and dependency lock were not checked
working tree: clean at the checked commit
```

## Scope boundary

This receipt proves the implementation and local deterministic tests at the
named commit. It does not prove VM native competition behavior, checkpoint
quality, convergence, a performance ranking, or formal research eligibility.
The canonical `FORMAL_RUN` entry remains blocked by the existing T1
release-runner migration.
