# Overnight M1/M2 Screening — 2026-11-29

## Status

This is a diagnostic screening record, not a paper-ready result set.
No neural-network training was run. Three fixed seeds (`42,43,44`) were intended
for every comparison, and all completed cells passed outcome/bit-conservation
checks. Several design-level defects found by independent result audit make the
completed results insufficient for a final scientific PASS.

## Evidence roots and provenance

- Exp-0 calibration inputs: `/private/tmp/overnight-evidence/m1m2-exp0-20261129-0245`
  - source commit `e0076a8943a845bb2f34626b7427ef4b03ac2c3d`
  - receipt `c0110cbaf985577d7d56f9a3806be53108b46bdd8061243e6f3bebe3fb7ae827`
  - status: partial/time-limited; SP load scan completed for both scenes.
- Main Exp-1/2/3 run: `/private/tmp/overnight-evidence/m1m2-main-20261129-0410`
  - source commit `5fa0d4f118a7c8229012b6939f5eb2ad01a7c0dc`
  - receipt `76448cefee3aba894fd09a2beaa8aa84efcdcd499a0a8421c12d2a31bab2596e`
  - status: timed out at the platform's 2-hour cap after Exp-1 complete, Exp-2 complete, and 24/30 Exp-3 main cells.
- Exp-4 4A corridor run: `/private/tmp/overnight-evidence/m1m2-exp4-corridor-20261129-0648`
  - source commit `4976d5252d337ac943e8e024f9658f6ce48e97b3`
  - receipt `bce26b4d3070018f1070f3942f450d551310858ed7beb073b2a8e2f7fc5d8aa4`
  - status: completed, 54 cells.
- Compact merged raw table: `/Users/lge/Desktop/topic/ANALYSIS/out/overnight-m1m2-20261129/raw_results.csv`

The main and Exp-4 runs use different frozen source commits. Their raw
receipts are valid, but they do not constitute one single-release experiment.

## Exp-0: load calibration

The SP-only scan selected the lower edge of the predeclared 10%–25% loss band:

| Scene | Offered Mbps | Mean loss |
|---|---:|---:|
| A | 900 | 12.80% |
| B | 500 | 17.66% |

Scene A 1080 Mbps also qualified at 21.65% loss, but its Dyn-Queue cells were
computationally prohibitive under the 2-hour run cap. The 900/500 pair is the
operational heavy point used below; this choice is based on runtime feasibility
as well as the predeclared loss band.

## Core results

### Exp-1 — FIFO commodity collapse / per-destination shadow

Three-seed mean delivered fraction:

| Scene | SP-Hop | Dyn-Queue | Sector-8 | Oracle Per-Dest |
|---|---:|---:|---:|---:|
| A | 0.8733 | 0.8031 | 0.5940 | 0.9022 |
| B | 0.8165 | 0.6830 | 0.7171 | 0.8323 |

Oracle improves over Dyn-Queue by 12.3%/21.9% relative in A/B, but only
3.3%/1.9% relative over SP-Hop. Therefore the predeclared M1 rule (which
requires improvement over both ordinary baselines) fails in both scenes.

**Verdict: KILL.** This is not merely a performance miss. The run uses the
general multi-commodity trace rather than the requested controlled four-commodity
shared-corridor trace; Dyn/Sector/Oracle use inconsistent queue units in the
measured build; Sector-8 indexed a peer's vector with the current satellite's
sector; and some cells have 1.5%–3.2% `IN_SYSTEM_AT_STOP`. Those defects are
sufficient to reject the current magnitude as causal evidence.

### Exp-2 — curvature proxy

Three-seed mean delivered fraction:

| Scene | SP-Hop | Dyn-Queue | Static-Floop proxy | Best Ricci proxy |
|---|---:|---:|---:|---:|
| A | 0.8733 | 0.8031 | 0.9543 | 0.9165 (beta=0.5) |
| B | 0.8165 | 0.6830 | 0.7806 | 0.6868 (beta=0.5) |

Ricci-Flow is below Static-Floop in both scenes (A −3.79 points; B −9.38
points). B shows a strong negative-curvature carrier signal, but the current
failure attribution uses the union of all incident edges, not the actual failed
edge; queue series omit in-service bits and mix link generations. The advertised
`κ_ER` is an explicit effective-resistance proxy, not a frozen Ollivier-Ricci
definition.

**Verdict: KILL as an M2/DRL direction; keep only as a diagnostic proxy.** The
curvature phenomenon is not established by the current metric.

### Exp-3 — retry / IPA-SPA

Complete three-seed 64 kbit means:

| Routing | Retry | Delivered fraction | Load amplification |
|---|---|---:|---:|
| SP-Hop | off | 0.8084 | 1.000 |
| Dyn-Queue | off | 0.6736 | 1.000 |
| SP-Hop | fixed on | 0.8052 | 1.257 |
| Dyn-Queue | fixed on | 0.5637 | 1.347 |

Dyn-Queue is already 16.7% relatively worse than SP-Hop with retries off. The six
exponential retry-on cells (3 seeds × 64/12 kbit) did not finish after two
separate attempts; no counterfactual or M2 sweep exists. The 12 kbit arm at
250 Mbps is packet-budget matched but is not a heavy-load arm and has ~99.7%
delivery with no overflow/timeout/retry.

**Verdict: BLOCKED / KILL current story.** The retry-amplification and IPA/SPA
claims are not established. The strong retry-off routing degradation is a real
lead for a separate study.

### Exp-4 — AoI oscillation and damping (4A corridor only)

Three-seed means for the 50 ms advertisement interval:

| Policy | Delivered fraction | P99 latency |
|---|---:|---:|
| Oracle Zero-AoI | 0.4432 | 0.2384 s |
| SP-Hop | 0.4353 | 0.2370 s |
| Dyn-Queue | 0.1424 | 0.2387 s |
| EWMA-0.3 | 0.1473 | 0.2383 s |
| Deadband-0.10 | 0.1477 | 0.2386 s |
| Hysteresis-100 ms | 0.1387 | 0.2386 s |

Zero-AoI and Dyn-Queue differ dramatically, but the comparison is invalid as
currently implemented: Dyn uses a normalized peer occupancy while Zero-AoI uses
raw packet counts; queue variance is a global mean of per-edge temporal variance,
not the required upstream/downstream `Var(q_{i-1})/Var(q_i)`. All P99 values sit
at the 240 ms deadline, and only the 4A corridor was run; 4B and the
`kappa_d` sweep are absent.

**Verdict: KILL current evidence; conditional HOLD only after unit/metric repair
and rerun.** The large delivery gap is a promising anomaly, not a demonstrated
AoI oscillation.

## Decision table

| Direction | Decision from this batch | Reason |
|---|---|---|
| 1. Per-destination shadow | **KILL** | Fails M1 against SP; scenario and fairness defects invalidate causal magnitude |
| 2. Ricci curvature | **KILL / diagnostic-only** | Ricci proxy consistently below Static-Floop; failure attribution not edge-specific |
| 3. Retry + IPA/SPA | **BLOCKED / KILL current story** | Exponential retry-on results and counterfactual evidence absent; 12 kbit arm not heavy |
| 4. AoI damping | **INVALID / conditional HOLD** | Strong raw signal but queue-unit and per-hop variance metrics are invalid; 4B missing |

## Required repairs before reopening any direction

1. Use a single frozen source commit for every compared cell and regenerate a
   combined receipt.
2. Construct the controlled four-commodity shared/divergent trace for Exp-1.
3. Normalize all queue scores to the same physical units and use the peer's
   destination sector, not the current satellite's sector.
4. Implement a frozen curvature definition, actual failed-edge attribution,
   in-service queue work, and generation-aware resource keys.
5. Finish exponential retry-on and one-action causal replay; keep 12 kbit as an
   explicitly non-heavy sensitivity or redesign the packet budget.
6. Implement per-hop variance propagation and consistent Zero-AoI units; add 4B
   and `kappa_d`; require 2/3 seed agreement.
7. Exclude `IN_SYSTEM_AT_STOP` from headline comparisons or force it to zero.

## Independent review and post-audit repairs

The implementation was reviewed by a separate subagent against a frozen
16-item criteria set. The core simulation release `5fa0d4f` passed all 16 items
for code behavior and ledger mechanics. A second independent result audit then
found design/metric defects that the criteria did not catch. The following
repairs were subsequently committed in `f837730`, with the full suite at
`1321 passed, 18 skipped`:

- Sector-8 now indexes the peer's sector vector using the peer-to-destination
  sector, not the current satellite's sector.
- Sector-8, per-destination oracle and zero-AoI scores are normalized to a
  common packet-capacity fraction.
- Goodput and path-switch rate use the actual demand measurement window rather
  than the hard-coded 9.3 s window.
- Terminal loss is separated from `IN_SYSTEM_AT_STOP`; censoring is no longer
  silently folded into loss.
- Exp-4 aggregate M1 requires a strict majority of AoI cells, not one of three.

These repairs were **not** used to rerun the historical results in this report.
The old numbers therefore remain diagnostic and cannot be upgraded to PASS by
the repaired analysis code alone.

## Repository and governance checks

- `CODE/scripts/maintenance_check.py --repo .`: 0 errors; external backup and
  dependency-lock checks not requested.
- `topic_status.py check`: local status matched the cached Issue #3; live remote
  freshness remained UNKNOWN.
- `three_end_check.sh --deep`: 10 warnings, 0 blockers. Warnings include the
  pre-existing `pigou-online-v2` lease drift, six worktrees vs a budget of two,
  one local-only branch, 51 VM manifests marked running, 54 VM run directories
  without receipts, VM disk at 87%, and one unreachable local commit.
