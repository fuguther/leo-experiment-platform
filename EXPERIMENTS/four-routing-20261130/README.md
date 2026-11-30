# Four-routing fixed matrix

This directory is the review and execution contract for the 2026-11-30
four-candidate matrix. It does not contain experimental results.

## Formal status

The repository's canonical `FORMAL_RUN` runner still targets the retired
`/data/论文/leo-direct-sim` path. Until that governance migration lands, an
execution from this branch is an **exact-release development or diagnostic run**
and must not be described as a formal result. See root `STATUS.md`.

## Entries

- Cell runner: `CODE/scripts/eight_routing_study.py`
- Matrix trainer / validation / test scheduler:
  `CODE/scripts/eight_routing_matrix.py`
- Frozen source contract: `matrix-contract.json`
- Independent review criteria: `criteria.json`
- Per-cell and 24-chart data contract: `data-contract.md`
- Source-to-code mapping and corrections: `source-to-code.md`
- Review-round-2 blocker disposition and evidence: `review-round-2.md`
- Review-round-2 frozen checks: `criteria-round-2.json`
- C1 independent-review remediation and native diagnostic:
  `c1-independent-review-remediation.md`
- C1 frozen review checks: `criteria-c1-review.json`

The scheduler has four stages:

```bash
python -m CODE.scripts.eight_routing_matrix --prefix ID --stage train
python -m CODE.scripts.eight_routing_matrix --prefix ID --stage validate
python -m CODE.scripts.eight_routing_matrix --prefix ID --stage test
python -m CODE.scripts.eight_routing_matrix --prefix ID --stage all
```

Use `--resume` to continue an interrupted attempt. The frozen matrix identity is
compared before any rerun; mismatches fail closed.

## Local operator acceptance

Run the contract-specific tests and the unchanged native observation/matrix
regression before considering a release:

```bash
PYTHONPATH=. /private/tmp/leo-four-routing-venv313/bin/python -m pytest \
  CODE/leo_sim/tests/test_four_routing_* \
  CODE/scripts/tests/test_eight_routing_matrix.py -q -rs
```

The scheduler partitions the supplied CPU list across active cells. Training
uses all available CPUs divided across at most four candidate workers;
validation and evaluation use explicit per-cell thread budgets rather than a
hard-coded assumption that every process needs four cores.

The frozen candidate identities are C1=`full`, C2=`auto`, C3=`upgrade`, and
C4=`full`. C2-auto retains separate checked-fluid and whole-packet proxy
domains and reports which domain supplied each IPA target; it must not be
described as checked-only IPA. Every cell writes `overhead.json` with explicit
measured/unavailable fields, and figure coverage remains fail-closed.

## Diagnostic pilot before the fixed matrix

The `--pilot` path runs 4 one-round candidate training cells on E03 seed 11,
with a separate C3 predictor-only pass on E03 seed 12,
4 validation cells on E01 seed 101, and 8 evaluation cells on the competing
E03 world with held-out seed 45. It exercises the native data sources behind F01-F24 without claiming the full
104-cell matrix or algorithm effectiveness:

```bash
python -m CODE.scripts.eight_routing_matrix --pilot \
  --prefix four-routing-pilot-YYYYMMDD \
  --workers 4 --cpu-list 0-15 --memory-limit-gib 64
```

`figure-data/metric-coverage.json` records actual chart data coverage.
F16 requires matching region coverage. F20 and F22 require independent
calibration and ablation runs, respectively.

## Exact-release development launch

After the branch commit is published as a development release:

```bash
T1_REMOTE_RUN_PYTHON=/data/论文/leo-t1-wt/envs/t1-four-routing-torch-py311-v1/bin/python \
CODE/scripts/remote/run-release-remote.sh \
  --release-id "$RELEASE_ID" \
  --run-id "four-routing-20261130-dev-01" \
  --mode development \
  --allow-historical-release \
  --input b4_checkpoint=/data/论文/leo-t1-wt/runs/pigou-20261128-sceneD-final-ext-s105-B4/cell/sim/ddqn/online.keras \
  --input b4_metadata=/data/论文/leo-t1-wt/runs/pigou-20261128-sceneD-final-ext-s105-B4/cell/sim/ddqn/metadata.json \
  --input b5_checkpoint=/data/论文/leo-t1-wt/runs/pigou-20261128-sceneD-final-ext-s105-B5/cell/sim/ddqn/online.keras \
  --input b5_metadata=/data/论文/leo-t1-wt/runs/pigou-20261128-sceneD-final-ext-s105-B5/cell/sim/ddqn/metadata.json \
  --timeout-seconds 30600 \
  --detach-session four-routing-20261130-dev-01 \
  -- python3 -m CODE.scripts.eight_routing_matrix \
       --prefix four-routing-20261130-dev-01 \
       --stage all --workers 6 \
       --cpu-list 0-23 --memory-limit-gib 64 --min-free-gib 20 --budget-hours 8
```

The release runner snapshots the two checkpoint files and their metadata
separately. The matrix reads them from `T1_INPUT_B4_CHECKPOINT`,
`T1_INPUT_B4_METADATA`, and the corresponding B5 variables.

No convergence claim follows from completing three fixed training rounds.
Selection uses validation seeds 101/102/103, which are disjoint from every test
seed recorded in `matrix-contract.json`.
