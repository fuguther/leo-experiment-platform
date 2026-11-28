# Pigou Protocol-Causality Diagnostic

Status: the 64 kbit main contrast and 12 kbit sensitivity have completed in
release-bound VM diagnostics. Both packet granularities recorded zero retry
-eligible failures at the tested Scene-A operating point.

## Question

Does queue loss and retry amplification still make dynamic queue routing worse
than SP-Hop after removing two non-causal shortcuts?

1. an intermediate satellite no longer discards a packet from an application
   deadline it cannot observe;
2. a shared-queue overflow grants no instantaneous source feedback. Loss becomes
   visible only when the source's current attempt clock ends.

## Implemented experiment semantics

- `retry.deadline_policy=endpoint_only` detaches transport forwarding from the
  application deadline. Delivery checks the application deadline at the
  destination, and the source checks it before admission.
- `retry.discovery=endpoint_timeout` schedules the source retry after the current
  attempt clock, never at the overflow instant.
- `retry.backoff_policy=fixed` uses the configured base backoff.
- `retry.backoff_policy=exponential` doubles both the attempt clock and backoff
  after each retry.
- Existing configurations that omit these optional fields retain the historical
  router-timer/local-failure/fixed behavior and config identity.

This is deliberate causal emulation, not a complete QUIC/TCP/CoAP stack. ACK
delay, an RTT/PTO estimator, receiver reassembly and duplicate suppression remain
unsupported.

## Arm plan

Generate the deterministic Scene-A plan:

```bash
python3 CODE/scripts/pigou_protocol_diagnostic.py \
  --out /private/tmp/pigou-protocol-plan-101 \
  --seed 101
```

The generator writes 10 arms plus `manifest.json`.

The same semantics are accepted by the remote cell entrypoint through an
explicit `retry` spec. Example main arm:

```bash
python3 CODE/scripts/pigou_study.py cell --spec '{"scene":"A","seed":101,"interval":0.05,"multiplier":2.8,"offered_mbps":235.0,"packet_bits":64000,"alg":"B1","retry":{"enabled":true,"max_retries":2,"retry_fraction":0.65,"backoff_s":0.04,"jitter_s":0.02,"attempt_timeout_s":0.24,"stop_reinject_at_s":9.3,"discovery":"endpoint_timeout","backoff_policy":"exponential","deadline_policy":"endpoint_only"}}'
```

Run this only through the release-bound VM diagnostic runner. It self-generates
the deterministic trace inside the receipted run.

Main contrast, 64 kbit, 235 Mbps, 2.8x pulse:

- `sp-retry-off`
- `sp-rto-exp`
- `dyn-retry-off`
- `dyn-rto-exp`

Separate sensitivities:

- `sp-rto-fixed`, `dyn-rto-fixed`: fixed versus 2x exponential backoff.
- `sp-granularity-64k`, `dyn-granularity-64k`,
  `sp-granularity-12k`, `dyn-granularity-12k`: matched 1.4x cohort with
  packet-count granularity changed from 64 kbit to 12 kbit.

The sensitivity arms must not be merged into the main headline.

## Metrics fixed before seeing results

`CODE/scripts/pigou_study.py` now reports:

- `tx_goodput` and `first_attempt_pdr`;
- `load_amplification` and `retry_reinjections`;
- `t_rec_onset_s` (the manuscript's formal `T_rec`, i.e. start of the
  sustained recovery interval);
- `t_rec_clear_s` (the auxiliary end time of that first complete interval);
- `t_rec_right_censored`, with threshold, bucket and streak length exported;
- `rgd_fraction_seconds`, plus observed bucket coverage;
- `hir`, measured as attempted ISL service hops divided by the current-time
  nominal shortest-path hops;
- `whr`, failed-transaction ISL service hops divided by all ISL service hops.

The formal recovery timestamp is the start of the streak, so immediate
recovery is correctly `T_rec=0`. `T_clear` is supplementary and does not replace
the predeclared model-selection score. Missing recovery buckets do not silently
count as successful or failed traffic.

## Survival rule

The main problem survives this diagnostic only if the predeclared main contrast
shows a material Dyn-Queue TxGoodput deficit together with excess load
amplification or recovery impairment under endpoint-visible loss. The result must
also survive fixed/exponential backoff and packet-granularity sensitivity.

If the effect disappears, record `GATE1_PHENOMENON_NOT_SUPPORTED` and do not tune
retry fraction, retry count or load until the story reappears.

One seed is diagnostic only. Promote to at least five predeclared test seeds only
after the paired main contrast survives. No result may be called protocol-compliant
until an RTT/PTO estimator and ACK semantics are implemented.

## Diagnostic outcome

At seed 101, neither `SP-Hop` nor `Dyn-Queue` produced an access overflow, ISL
overflow, deadline expiry or retry reinjection in either the 64 kbit main cohort
or the 12 kbit sensitivity cohort. Retry-on and retry-off arms were therefore
identical by construction. Dynamic queue routing reduced TxGoodput relative to
SP-Hop by about 0.011 percentage points at 64 kbit and 0.013 percentage points
at 12 kbit, with immediate recovery (`T_rec=0`) in all four successful
comparisons.

The original retry-storm claim is not supported at this operating point. This is
one diagnostic seed and does not establish that retry cascades cannot occur in
other LEO workloads.

## AGE-1 focused mechanism test

After the retry hypothesis failed, the retained narrow question is whether stale
queue state alone makes local detouring reduce network-level deadline delivery
under high load.

Use Scene B, seed 41, 150 Mbps, 2.5x pulse, 64 kbit packets and retry disabled.
Keep the same control schedule, trace bytes and public ephemeris fallback setting
across information-age arms.

- `sp`: SP-Hop with no queue scoring.
- `stale-10`: B2 with the current admissible advertised state.
- `stale-50`: B2 with source measurements younger than 50 ms withheld.
- `stale-100`: B2 with source measurements younger than 100 ms withheld.
- `fresh-current`: B2 with `state_source=ideal_current`, an explicitly labeled
  diagnostic oracle that is never presented as deployable information.

The primary causal series is `J(fresh)-J(age)` for age in `{0,50,100} ms`.
Pending packets at the stop time are reported as right-censored. The diagnostic
runner may emit a summary when `allow_in_system_at_stop=true`, but production
runs retain the zero-in-system gate.

Do not attribute the entire B2-vs-SP difference to queue age. SP-Hop also changes
the action rule. AGE-1 survives only if the B2 arms themselves degrade
monotonically as the allowed source age increases and fresh-current reverses the
degradation under the same route scorer.

## AGE-1 outcome

Five independent Scene-B seeds at 220 Mbps completed for allowed queue-measurement
ages of 0, 50 and 100 ms. All 15 runs passed release-bound receipt verification.
Within each seed, the three arms had identical `IN_SYSTEM_AT_STOP` PID sets.

Relative to 0 ms, the 100 ms arm reduced mean TxGoodput by 0.475 percentage
points (paired 95% CI 0.001 to 0.948 points, unadjusted p=0.0498), reduced burst
PDR by 1.462 points (p=0.0487), and increased WHR by 0.555 points (p=0.0101).
The 50 ms arm was not distinguishable from 0 ms. The 100 ms Tx difference had a
negative sign in all five seeds, while successful-delivery P95/P99 latency had no
consistent direction.

This establishes a plausible high-load freshness threshold, not a broad
retry-cascade problem. The effect size is small. A simple age-aware damping or
freshness threshold must be tested before attributing the opportunity to a new
learning method.
