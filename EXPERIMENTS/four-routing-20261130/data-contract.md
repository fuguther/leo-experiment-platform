# Four-routing data contract

## Per-cell files

Each training, validation, or test cell writes atomically under its own cell
directory before a dependent stage proceeds:

- `summary.json`: schema `four-routing-cell/v2`; execution identity, receipt,
  full cohort, QoS, AoI, OD, paths, resource use, capture counts, and claim
  boundary.
- `sim/receipt.json`: native kernel receipt, not a copied or synthesized result.
- `packet-outcomes.jsonl.gz`: every offered packet with fate, traffic class,
  delivered latency, propagation, serialization service, residual wait, and path.
- `timeline.jsonl.gz`: packet-stratified representative lifecycle trace.
- `decisions.jsonl.gz`: packet-stratified representative decisions; all-decision
  action counts remain in `summary.json`.
- `resource-events.jsonl.gz`: all ISL enqueue attempts plus sampled candidate
  offers and representative queue-state/topology events.
- `topology-trace.jsonl.gz`: exact output-only topology transition records.
- `representative-trajectories.json`: representative full paths, decisions, and
  timeline events for review.
- `sim/online.pt`, `sim/metadata.json`, `sim/resume.pt`,
  `sim/resume-manifest.json`: model/training artifacts for candidates.

## Matrix files

- `matrix-manifest.json` and `matrix-frozen.json`: exact frozen matrix identity.
- `training-checkpoints.json`: all three checkpoints per candidate.
- `training-sufficiency.json`: common budget and execution sufficiency without a
  convergence claim.
- `checkpoint-selection.json`: independent validation-only selection.
- `test-summaries.json`: all completed 104 test cells when complete.
- `figure-data/F01..F24`: figure-input tables derived only from native cells.
  Unavailable data is explicit; no mock numeric result is inserted.

## 24 chart data classes

F01 topology, F02 AoI, F03 architecture, F04 training, F05 matrix, F06
load/QoS, F07 delivery CDF, F08 tail CCDF, F09 latency decomposition, F10 OD,
F11 performance phase, F12 Pareto, F13 spatial congestion, F14
distance-time congestion, F15 flow migration, F16 mitigation/spread,
F17 dynamics, F18 packet paths, F19 event/causal trace, F20 prediction
calibration, F21 resource cost, F22 ablations, F23 training/generalization, and
F24 engineering cost.

`F14`, action-level `F16`, independent calibration `F20`, and ablation rows may
be marked unavailable when the exact required contract was not run. That is a
correctness-preserving absence, not a zero.
