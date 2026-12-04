#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_HOST="${T1_REMOTE_HOST:-vm}"
REMOTE_ROOT="${T1_REMOTE_ROOT:-/data/论文/leo-t1-wt}"
SSH_BIN="${SSH_BIN:-/usr/bin/ssh}"
REMOTE_RUN_PYTHON="${T1_REMOTE_RUN_PYTHON:-$REMOTE_ROOT/envs/t1-linux-aarch64-py311-pkgset-v1/bin/python}"

die() { printf '[run-release] %s\n' "$*" >&2; exit 2; }
usage() {
    cat <<'EOF'
Usage:
  run-release-remote.sh --release-id ID --run-id ID --mode diagnostic|development \
      [--config PLAN_PATH] [--input NAME=VM_PATH]... [--seed N] \
      [--resource-group NAME] [--timeout-seconds N] [--allow-historical-release] \
      -- python3 ARGS...

Use an entrypoint committed under CODE/ or python3 -m leo_fast.experiment_runner.
For the V2.2 entrypoint, --config is the plan path on the VM. The runner snapshots
that file and assigns the batch output directory and source provenance.
Formal execution remains on the existing authorized runner; this entrypoint
cannot select formal mode. T1_REMOTE_RUN_PYTHON can override the established
T1 conda interpreter when the VM environment changes. By default the selected
release must exactly match /data/论文/leo-t1-wt/CURRENT.json; historical
reproduction requires the explicit --allow-historical-release switch.
EOF
}
quote() { printf -v REPLY '%q' "$1"; }
remote() {
    local command="" quoted argument
    for argument in "$@"; do
        quote "$argument"
        quoted="$REPLY"
        command+="${command:+ }$quoted"
    done
    "$SSH_BIN" -o BatchMode=yes "$REMOTE_HOST" "$command"
}

[[ "$REMOTE_ROOT" == "/data/论文/leo-t1-wt" ]] || die "T1_REMOTE_ROOT must remain /data/论文/leo-t1-wt"
[[ -x "$SSH_BIN" ]] || die "SSH executable is unavailable: $SSH_BIN"
release_id=""; run_id=""; mode=""; config=""; seed=""; resource_group=""; timeout_seconds="1800"
allow_historical_release=0
inputs=(); argv=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --release-id) [[ $# -ge 2 ]] || die "--release-id requires a value"; release_id="$2"; shift 2 ;;
        --run-id) [[ $# -ge 2 ]] || die "--run-id requires a value"; run_id="$2"; shift 2 ;;
        --mode) [[ $# -ge 2 ]] || die "--mode requires a value"; mode="$2"; shift 2 ;;
        --config) [[ $# -ge 2 ]] || die "--config requires a path"; config="$2"; shift 2 ;;
        --input) [[ $# -ge 2 ]] || die "--input requires NAME=PATH"; inputs+=("$2"); shift 2 ;;
        --seed) [[ $# -ge 2 ]] || die "--seed requires an integer"; seed="$2"; shift 2 ;;
        --resource-group) [[ $# -ge 2 ]] || die "--resource-group requires a name"; resource_group="$2"; shift 2 ;;
        --timeout-seconds) [[ $# -ge 2 ]] || die "--timeout-seconds requires an integer"; timeout_seconds="$2"; shift 2 ;;
        --allow-historical-release) allow_historical_release=1; shift ;;
        --) shift; argv=("$@"); break ;;
        --help|-h) usage; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[[ "$release_id" =~ ^[0-9a-f]{40}-[0-9a-f]{64}$ ]] || die "invalid full release ID"
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]] || die "invalid run ID"
[[ "$mode" == diagnostic || "$mode" == development ]] || die "mode must be diagnostic or development; formal is not accepted here"
[[ "${#argv[@]}" -gt 0 && ( "$(basename "${argv[0]}")" == python || "$(basename "${argv[0]}")" == python3 ) ]] \
    || die "command must begin with python/python3 and a permitted entrypoint in the release"
[[ "$timeout_seconds" =~ ^[0-9]+$ ]] || die "timeout must be an integer"
[[ -z "$seed" || "$seed" =~ ^-?[0-9]+$ ]] || die "seed must be an integer"
if [[ "${argv[1]:-}" == -m && "${argv[2]:-}" == leo_fast.experiment_runner ]]; then
    [[ -n "$config" ]] || die "V2.2 requires --config PLAN_PATH"
elif [[ -n "$config" && "$config" == /* ]]; then
    die "CODE entrypoints require a release-relative config path"
fi
[[ "/$config/" != *"/../"* ]] || die "config path must not contain .."
for input in "${inputs[@]-}"; do
    [[ -n "$input" ]] || continue
    [[ "$input" == *=* ]] || die "each input must use NAME=VM_PATH"
done

helper="$REMOTE_ROOT/releases/$release_id/CODE/scripts/remote/release_protocol.py"
if [[ "$allow_historical_release" -eq 0 ]]; then
    current_check='import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1])
if p.is_symlink() or not p.is_file():
    raise SystemExit("CURRENT.json is missing or unsafe")
d=json.loads(p.read_text(encoding="utf-8"))
recorded=d.pop("pointer_sha256","")
actual=hashlib.sha256(json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
if d.get("schema") != "t1-current-release/v2" or not recorded or recorded != actual:
    raise SystemExit("CURRENT.json is invalid")
print(d.get("release_id", ""))'
    current_release_id="$(remote "$REMOTE_PYTHON" -c "$current_check" "$REMOTE_ROOT/CURRENT.json")" \
        || die "current release identity is missing or invalid; refusing to run a stale release"
    [[ "$current_release_id" == "$release_id" ]] \
        || die "requested release is not CURRENT.json; historical runs require --allow-historical-release"
fi

remote_argv=("$REMOTE_RUN_PYTHON" "$helper"
    run --release-id "$release_id" --run-id "$run_id"
    --release-root "$REMOTE_ROOT/releases" --runs-root "$REMOTE_ROOT/runs" --mode "$mode"
    --timeout-seconds "$timeout_seconds")
[[ -z "$config" ]] || remote_argv+=(--config "$config")
[[ -z "$seed" ]] || remote_argv+=(--seed "$seed")
[[ -z "$resource_group" ]] || remote_argv+=(--resource-group "$resource_group")
for input in "${inputs[@]-}"; do
    [[ -n "$input" ]] || continue
    remote_argv+=(--input "$input")
done
if [[ "$allow_historical_release" -eq 1 ]] && remote "grep" -q -- '--allow-historical-release' "$helper"; then
    remote_argv+=(--allow-historical-release)
fi
remote_argv+=(-- "${argv[@]}")
remote "${remote_argv[@]}" || die "T1 diagnostic/development run failed; inspect its isolated run receipt and logs"
