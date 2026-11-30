# Four-routing data contract

## Per-cell files

Each training, validation, or test cell writes atomically under its own cell
directory before a dependent stage proceeds:

- `summary.json`: schema `four-routing-cell/v4`; execution identity, receipt,
  full cohort, QoS, AoI, OD, paths, resource use, capture counts, and claim
  boundary.
- `sim/receipt.json`: native kernel receipt, not a copied or synthesized result.
- `packet-outcomes.jsonl.gz` records every offered packet. It joins the frozen
  emission flow and sequence, native fate, latency, queue and service time,
  observed ISL wire work, native receive order and completed ISL hops.
- `delivery-cdf.jsonl.gz` contains every distinct delivery jump and the
  observation endpoint. The denominator is the frozen total offered cohort.
- `timeline.jsonl.gz`: packet-stratified representative lifecycle trace.
- `decisions.jsonl.gz`: packet-stratified representative decisions; all-decision
  action counts remain in `summary.json`.
- `resource-events.jsonl.gz`: sampled candidate queries, all post-query
  decisions, packet-stratified accepted enqueue attempts, and sampled
  queue-state/topology events. Candidate queries are explicitly not arrivals.
- `topology-trace.jsonl.gz`: exact output-only topology transition records.
- `summary.json.topology.topology_positions`: native Walker start-of-run
  satellite subpoints (lat/lon/altitude) for F01/F13/F14 joins.
- `queue-windows-20ms.jsonl.gz` holds native directed-generation queue
  windows, exact occupancy-duration histograms, and excess-over-threshold
  integrals. `summary.json` indexes that file and records its digest.
- `inputs/*/exogenous-regions.json` freezes the directed minimum-propagation
  hot reference path union and adjacency distance before routing. Region
  joins record their own hash. Worlds without hot reference links have
  unavailable region metrics.
- `summary.json.engineering_cost`: per-cell max RSS, CPU user/system time and
  CPU affinity count measured in the cell process; thread count stays in the
  learning diagnostics.
- `overhead.json`: complete overhead schema with measured process CPU/RSS,
  cell wall time, parameter count and actor-forward P50/P99 when available.
  The control-beacon field is explicitly nominal configuration, not a measured
  per-ISL rate. Training-only wall time, MAC, feature-build and corridor-lookup
  remain explicit `null` values with reasons rather than synthetic estimates.
- `summary.json.learning.c1_b2_runtime` and `summary.json.learning.c1_gradient`
  record legal off-diagonal pair counts, structural/nonzero overlap rates, CF
  activation, B2 gradient norm and thresholded parameter participation.
- `summary.json.labels.c1_coverage_by_{load,age,congestion,hop}`,
  `c1_right_censored`, reason counts and
  `c1_downstream_resource_unsupervised_ratio` make missing supervision visible;
  none is converted into a positive label.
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

`F14` uses topological distance to the frozen region. F16 requires matching
exogenous identities and active-link coverage, then reports policy-level
Relief, net spread and positive spread relative to SP. F20 requires
independent intervention labels. F22 requires executed ablation cells.
F19 points to the native resource, timeline and decision streams.

Cell reuse verifies the request and scenario input hashes, code and release
identity, output digests, and the native receipt with decision and timeline
stream bindings. Older summary schemas stay readable as historical evidence.
Old successful-packet quantiles labelled as delivery CDF are excluded from
the active F07 export.

Decision event files remain a packet-stratified representative sample for disk
and throughput control. Exhaustive action/legality/switch counters,
observation-missing counts and candidate-count distributions stay in every
cell summary, so the sample is auditable without being misrepresented as a
full decision dump. RFC 4737 reordering is exported through F24 in addition to
the per-cell summary.
