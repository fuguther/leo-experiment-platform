# Isolated review repair — NOT READY / NOT RUN

Base: PR #35, exact commit `0d0b658276644485ffce5d4410fb03e1b1d1e581`.
This branch is a proposed source repair, not an approval of PR #35, not a
validated release, not a VM run, and not evidence of algorithm effectiveness.
No existing run, main branch, or PR #35 head was modified by this repair.

## Code changes awaiting execution verification

- Online C1/C2 mirror reads now use matching first-hop direction, peer and
  generation, not only candidate slot number. C2 retains the slow base rather
  than executable logits. PPO stores/reconstructs the online behavior context.
- New independent simulation rounds restore weights, optimizer state and RNG,
  but do not restore old PPO rollouts or transient controller state. DQN replay
  may persist with a rollout ID; auxiliary labels are limited to the current
  rollout. Return recursion resets at terminal events.
- C3 first-hop labels no longer supervise downstream or padded resource
  positions; scenario copies are eligible only at the same first-hop instant.
- Runtime metadata carries exact nanosecond/packet/destination identity outside
  the learned feature tensor. This changes observation width; old checkpoints
  MUST NOT be reused. This is a time/identity representation repair, not a
  proof that every native decision has an unambiguous event ID.
- C1/C3 query times are relative to decision time. C2 queue/velocity/ledger
  features use consistent capacity-fraction units. C3 first-hop query is now
  at the decision instant in both scenarios; suffix accumulation is reset per
  scenario.
- Unselected candidate inspections are excluded from the arrival trace; actual
  rejected control enqueues are logged, accepted counts distinguish rejection,
  and control/data ID namespaces are separated. Empty future-arrival windows
  no longer get automatically excluded. Replay generation is skipped in eval.
- Added regression tests for mirror memory, rematch, round isolation, terminal
  return, feature units, timestamp joins and C3 supervision mask. Existing
  resume expectation is deliberately corrected: a new PPO rollout is empty,
  not a copy of old samples.

## Still blocking experimental eligibility

1. Native replay certification: full horizon coverage, capacity/contact/TTL/
   service-rate/event-order validation and baseline replay agreement with
   native acceptance/completion logs. Current `certified_contract=True` is
   NOT sufficient evidence. Attempt caps, duplicate decision keys and partial
   traces must fail closed. The old tail/IPA labels remain unvalidated.
2. C1/C2 auxiliary targets still require correct resource/query-time units and
   actual IPA busy-period labels; C3 requires certified downstream labels.
   C3 long corridors currently often use fallback because of the
   `remaining_hops <= M` scenario validity rule; correcting that requires
   complete legal path/physical suffix construction, not removing the guard
   blindly.
3. C4 centralized/team critic and true credit assignment have not been repaired.
4. Complete legal multi-snapshot history, remaining path geometry, local
   attempt-rate and commitment semantics, and partial-horizon settlement.
5. PPO truncation/complete cohort return, reward contract and training budget.
   Separate train worlds, matched baseline provenance and independent validation
   still required.
6. Uniform AoI intervention for the baselines; actual age feasibility, correct
   baseline IDs, and calibrated higher-load matrix.
7. Whole-network time-weighted queue windows and actual service work,
   background harm, inference timing, durable identity-safe resume, and
   independent release/formal-run authorization.

## Verification requested

Run the new focused regression suite and the complete pre-existing test suites
in the authorized development checkout; run the required maintenance check.
Check observation contract dimensions across all consumers. Execute small
native competitive-topology diagnostics on VM only after remaining core defects
are repaired, bind release identity, and obtain independent verification.
No test, simulation, maintenance check or VM execution was performed by the
web-based repair author. No convergence/performance claim is made.
