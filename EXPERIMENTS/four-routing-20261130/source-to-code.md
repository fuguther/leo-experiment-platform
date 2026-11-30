# Four-routing source-to-code map

Status: Native integration under review. The applicable gates are listed below.

This file maps the supplied reports and the 2026-11-30 operator contract to the
platform implementation. It is deliberately not a performance or convergence
claim. The exact field-level map, line spans, call sites, tests, hashes and
known deviations are in [source_to_operator.csv](source_to_operator.csv).

## Implemented paths

| Algorithm / contract | Implemented mechanism | Platform call chain | Acceptance evidence |
|---|---|---|---|
| C1 PA-MSC-DMD | A′, busy-period MSC, candidate coupling, leaky DMD, separate workload/saturation/externality masks, post-commit mirror advancement, native global cohort terminal rewards and source-timed 400 ms bootstrap | `PAMscDmdActor` → `PAMSCDMDAgent` → native kernel | `test_four_routing_c1_contract.py` and integration fixtures |
| C2 IPA-PMC-Mirror | Recursive PMC, explicit checked-vs-whole-packet data IPA domains, current-omega PPO reconstruction, two-head team/local critic, configurable mixed advantage, native RU update and a real failure dual | `IPAPMCMirrorActor` → `IPAPMCMirrorAgent` → native kernel | `test_four_routing_c2_contract.py` and native rollout fixture |
| C3 PA-MSC-Pair | Certified fixed-arrival replay, factual end-to-end background tail base, time-decayed ResourceKey control and predictor-only collection before frozen-predictor PPO | `PAMSCPairActor` / `pair_replay.py` → `PAMSCPairAgent` → native kernel | `test_four_routing_c3_contract.py` and matrix warmstart fixture |
| C4 AETHER-RL | Action-conditioned evidence with source/confidence/future/conflict metadata, straight-through Gate, deterministic online argmax, online-selection Double-Q, action-context central TD on native non-overlapping intervals and masked cohort-scaled `e_target` | `AETHERActor` / `AETHERCentralCritic` → `AETHERAgent` → native kernel | `test_four_routing_c4_contract.py` and paired forced-action fixture |
| Shared base | exact decision identity transport, causal arrived-only observations, resource/query labels, global cohort terminal reward stream, episode-isolated packet returns, two-head team/local credit, checkpoint identity, exhaustive decision counters, 20 ms native queue integrals and `overhead.json` | `observation.py`, `features.py`, `labels.py`, `training.py`, `agents/four_routing.py`, `kernel.py`, `eight_routing_study.py` | `test_four_routing_common_contract.py`, integration and matrix tests |

C1 independent-review remediation is mapped item by item in
[c1-independent-review-remediation.md](c1-independent-review-remediation.md).
The native diagnostic currently observes zero structural B2 overlap and zero
CF activation on the deterministic competing fixture. That is a negative
coordination result, not a completed cross-node coordination redesign.

The v5 operator defaults are `C1-SF`, `C2-auto`, `PA-MSC-Pair` and AETHER’s
adapted online spec. `C2-auto` is explicitly an adapted arm: it selects a
certified fluid label when available and otherwise selects the separately
named data-only whole-packet proxy. It is not reported as checked-only IPA.
Explicit corrected variants are `C1-FIX` and `C2-FIX`; they carry distinct
checkpoint identity. C3 upgrade switches are independent (`recursive_eta`,
`background_tail`, optional ledger, `slow_fast`).

## Source assumptions and adaptations

- C1 now consumes an exhaustive native cohort-terminal reward stream, bins
  discounts at 10 ms and bootstraps from the true 400 ms boundary. The
  original numeric saturation and overflow constants and several B2/candidate
  approximation fields remain explicit `FIX`/proxy semantics.
  A missing/late exact boundary is retained only as a reported fallback and
  forces `reward_stream_exact_10ms=false`.
- C1 B1 no longer treats queue net change as arrival load. Arrival prior is
  valid only when a true measured arrival field is present. Endpoint flags no
  longer double-count control occupancy. C1-SF keeps its `[0,1]` workload
  bound and masks out-of-range targets; C1-FIX is a separately named bounded
  extension with a declared larger workload range.
- C1 B2 now uses cumulative shared-resource access-time difference exactly
  once, plus native activation/gradient diagnostics. On the local deterministic
  native fixture structural overlap and CF activation are both zero, so the
  current B2 mechanism is not considered validated for real coordination.
- C2 keeps its fluid reverse scan and a separate data-only whole-packet proxy.
  The matrix selects `auto`: checked-fluid labels win when certified, otherwise
  the selected target is tagged `whole_packet_proxy`. Control packets are not
  counted as background IPA arrivals, missing background terminal fates mask
  the proxy, shared control backlog remains in the physical prestate, and
  selected-domain coverage is reported. RU uses complete-cohort costs. The
  frozen training contract enables the three-rollout failure dual with FR≤0.05
  and applies `lambda` through the overflow penalty. `alpha=0` (team advantage)
  is the main target; 0.5/1.0 are labelled generic local-packet ablations, not
  exact IPA returns.
- C3 uses fixed-arrival single-link sensitivity. The tail upgrade joins the
  local completion shift to the factual native end-to-end terminal time.
  Missing terminal fates and uncertified resource times remain masked.
  The matrix uses E03 seed 12 for predictor collection and E03 seed 11 for
  policy rounds.
- C4's dense training target remains critic-estimated and explicitly named as
  `offered_cohort_scaled_critic_advantage/v1`. The native forced-action
  harness supports independent calibration in deterministic frozen-policy
  worlds. It verifies the prefix, settlement and checkpoint identity. The
  accepted calibration workflow still needs a preselected VM sample and a
  held-out calibration report.
- AETHER team intervals use the real global decision stream and a separate
  `done_global` flag. Packet-terminal events do not terminate the team stream;
  stop-time pending packets receive an explicit training-only terminal proxy.
- AETHER team credit reaches the actor through the masked `e_target` target.
  A direct team-advantage policy-gradient term is disabled because replay is
  off-policy; no uncorrected surrogate is silently added to the actor loss.
- The active diagnostic matrix remains E01–E07 with 104 test cells.
- C4 team reward currently contains delay, tail, loss and good-bit terms.
  `Delta control_bits` and downstream-exposure calibration are not claimed.
- Full-chain feature/corridor latency and MACs remain unmeasured; `overhead.json`
  keeps those fields null with reasons and does not relabel partial timing as a
  complete deployment benchmark.
- Whole-packet C2 proxy coverage and C1 busy-period coverage are measured, not
  presumed; zero or low coverage blocks a claim that those heads were trained
  sufficiently.

## Known remaining gates

- Canonical `FORMAL_RUN` remains blocked by the existing T1 release-runner
  migration; a development/diagnostic run retains that label explicitly.
- No VM native competition run, training convergence claim, or algorithm
  effectiveness claim is made by this checkout.
- C3 native training coverage beyond the locally verified resource and query
  domain remains to be measured. C4's paired native replay has a deterministic
  fixture result. There is no VM calibration evidence.
- A future high-load matrix must be independently approved and frozen before
  launch; changing it after seeing algorithm outcomes is prohibited.

## Verification entry

Local operator and integration checks are run from the repository root with
the dedicated CPU PyTorch environment, for example:

```bash
PYTHONPATH=. /private/tmp/leo-four-routing-venv313/bin/python \
  -m pytest CODE/leo_sim/tests/test_four_routing_* CODE/scripts/tests/test_eight_routing_matrix.py -q -rs
```

The exact command/output receipt and commit identity are recorded in the draft
PR. Local tests are not VM execution, GitHub CI, independent review, or formal
authorization.
