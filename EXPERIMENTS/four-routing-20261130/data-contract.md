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
- `resource-events.jsonl.gz`: sampled candidate queries, all post-query
  decisions, packet-stratified accepted enqueue attempts, and sampled
  queue-state/topology events. Candidate queries are explicitly not arrivals.
- `topology-trace.jsonl.gz`: exact output-only topology transition records.
- `summary.json.topology.topology_positions`: native Walker start-of-run
  satellite subpoints (lat/lon/altitude) for F01/F13/F14 joins.
- `summary.json.queue_windows_20ms`: native queue-transition windows enriched
  with directed-link straight-line range and satellite/peer subpoints; spatial
  region labels remain explicit unavailable because no frozen region contract
  exists for this matrix.
- `summary.json.engineering_cost`: per-cell max RSS, CPU user/system time and
  CPU affinity count measured in the cell process; thread count stays in the
  learning diagnostics.
- `representative-trajectories.json`: representative full paths, decisions, and
  timeline events for review.
- `sim/online.pt`: actor-only deployment artifact.
- `sim/resume.pt`: complete training state (critic/central critic, optimizers,
  rollout identity, replay, RNG and mirror/ledger state).
- `sim/metadata.json`, `sim/resume-manifest.json`: content-addressed identity.

## Matrix files

- `matrix-manifest.json` and `matrix-frozen.json`: exact frozen matrix identity.
- `training-checkpoints.json`: all three checkpoints per candidate.
- `training-sufficiency.json`: common budget and execution sufficiency without a
  convergence claim.
- `checkpoint-selection.json`: independent validation-only selection.
- `test-summaries.json`: all completed 104 test cells when complete.
- `figure-data/F01..F24`: figure-input tables derived only from native cells.
  `metric-coverage.json` records implemented, partial, and unavailable sources;
  no mock numeric result is inserted.

## 24 chart data classes

F01 topology, F02 AoI, F03 architecture, F04 training, F05 matrix, F06
load/QoS, F07 delivery CDF, F08 tail CCDF, F09 latency decomposition, F10 OD,
F11 performance phase, F12 Pareto, F13 spatial congestion, F14
distance-time congestion, F15 flow migration, F16 mitigation/spread,
F17 dynamics from exact queue-transition 20 ms windows, F18 packet paths, F19 event/causal trace, F20 prediction
calibration and label-match diagnostics, F21 resource cost, F22 ablations,
F23 training/generalization, and F24 engineering cost.

`F14` has native directed-link distance and time windows but no fabricated
spatial-region labels. Action-level `F16`, independent calibration `F20`, and
ablation rows remain unavailable when the exact required experiment was not
run. That is a correctness-preserving absence, not a zero. `F19` points to the
raw native resource/timeline/decision streams and does not turn them into a
network-wide counterfactual.
