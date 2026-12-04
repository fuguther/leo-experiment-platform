#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_WORKSPACE="${LOCAL_WORKSPACE_DIR_OVERRIDE:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
REMOTE_HOST="${T1_REMOTE_HOST:-vm}"
REMOTE_ROOT="${T1_REMOTE_ROOT:-/data/论文/leo-t1-wt}"
SSH_BIN="${SSH_BIN:-/usr/bin/ssh}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REMOTE_PYTHON="${T1_REMOTE_PYTHON:-python3}"
EXPECTED_REPOSITORY="fuguther/leo-experiment-platform"

die() { printf '[publish-release] %s\n' "$*" >&2; exit 2; }

usage() {
    cat <<'EOF'
Usage:
  scripts/remote/publish-release-remote.sh --commit FULL_40_CHARACTER_SHA [--development-release]

Builds a deterministic package from a clean task worktree's exact Git object,
verifies the file manifest, then atomically publishes it under the T1-only VM
root /data/论文/leo-t1-wt/releases/<release-id>. It never writes to the formal
deployment root. By default the commit must be the local main HEAD and exactly
match advertised GitHub refs/heads/main; the installed release then becomes the
VM CURRENT.json target. --development-release is explicit, never updates
CURRENT.json, and cannot be run through the default current-release runner.
For V2.2, set T1_REMOTE_RUN_PYTHON to the target Python environment with
pybind11 and leo_fast runtime dependencies. T1_REMOTE_CMAKE and T1_REMOTE_CXX
can select target build tool paths. The target builds and seals _leo_core
before making the release visible.
EOF
}

commit=""
development_release=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --commit) [[ $# -ge 2 ]] || die "--commit requires a full SHA"; commit="$2"; shift 2 ;;
        --development-release) development_release=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || die "--commit must be a lowercase full 40-character SHA"
[[ "$REMOTE_ROOT" == "/data/论文/leo-t1-wt" ]] || die "T1_REMOTE_ROOT must remain /data/论文/leo-t1-wt"
[[ -x "$SSH_BIN" ]] || die "SSH executable is unavailable: $SSH_BIN"
[[ -f "$LOCAL_WORKSPACE/.git" || -d "$LOCAL_WORKSPACE/.git" ]] || die "local T1 worktree is not a Git checkout"

install_command=("$REMOTE_PYTHON")
if [[ -d "$LOCAL_WORKSPACE/cpp_core" ]]; then
    [[ -n "${T1_REMOTE_RUN_PYTHON:-}" ]] || die "V2.2 requires T1_REMOTE_RUN_PYTHON on the target"
    install_command=(env)
    [[ -z "${T1_REMOTE_CMAKE:-}" ]] || install_command+=("T1_CMAKE=$T1_REMOTE_CMAKE")
    [[ -z "${T1_REMOTE_CXX:-}" ]] || install_command+=("CXX=$T1_REMOTE_CXX")
    install_command+=("$T1_REMOTE_RUN_PYTHON")
fi

bundle="$(mktemp -d "${TMPDIR:-/tmp}/leo-release.XXXXXX")"
cleanup_local() { rm -rf "$bundle"; }
trap cleanup_local EXIT

build_args=(--repo "$LOCAL_WORKSPACE" --commit "$commit" --out "$bundle"
    --expected-repository "$EXPECTED_REPOSITORY")
if [[ "$development_release" -eq 0 ]]; then
    build_args+=(--required-local-branch main --required-remote-ref refs/heads/main)
fi
build_json="$("$PYTHON_BIN" "$SCRIPT_DIR/release_protocol.py" build "${build_args[@]}")" \
    || die "exact-commit build or source audit failed"
release_id="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(sys.stdin)["release_id"])' <<<"$build_json")"
[[ "$release_id" =~ ^[0-9a-f]{40}-[0-9a-f]{64}$ ]] || die "release builder returned an invalid release ID"
backup_status="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(sys.stdin)["remote_backup"]["status"])' <<<"$build_json")"
remote_bootstrap_dir="$REMOTE_ROOT/releases/.bootstrap/$release_id"

remote_quote() {
    printf -v REPLY '%q' "$1"
}

remote() {
    local command="" quoted argument
    for argument in "$@"; do
        remote_quote "$argument"
        quoted="$REPLY"
        command+="${command:+ }$quoted"
    done
    "$SSH_BIN" -o BatchMode=yes "$REMOTE_HOST" "$command"
}

remote_write() {
    local path="$1"
    remote_quote "$path"
    "$SSH_BIN" -o BatchMode=yes "$REMOTE_HOST" "cat > $REPLY"
}

# Before the commit-bound helper is available, a small guard creates a unique
# bootstrap directory beneath the isolated T1 root and rejects symlink paths.
ensure_code='from pathlib import Path; import sys; root=Path("/data/论文/leo-t1-wt"); assert all(p.is_dir() and not p.is_symlink() for p in (root, *root.parents)), "T1 root path missing or unsafe"; releases=root/"releases"; releases.mkdir(exist_ok=True); assert releases.is_dir() and not releases.is_symlink(), "releases path unsafe"; parent=releases/".bootstrap"; parent.mkdir(mode=0o700, exist_ok=True); assert parent.is_dir() and not parent.is_symlink(), "bootstrap path unsafe"; target=parent/sys.argv[1]; target.mkdir(mode=0o700); assert not target.is_symlink()'
remote "$REMOTE_PYTHON" -c "$ensure_code" "$release_id" \
    || die "could not create isolated T1 bootstrap directory"
remote_write "$remote_bootstrap_dir/release_protocol.py" < "$SCRIPT_DIR/release_protocol.py"
remote_write "$remote_bootstrap_dir/deployment_guard.py" < "$SCRIPT_DIR/deployment_guard.py"
remote "$REMOTE_PYTHON" "$remote_bootstrap_dir/release_protocol.py" prepare-incoming --release-id "$release_id" \
    || die "VM refused the unique release incoming attempt"

incoming="$REMOTE_ROOT/releases/incoming/$release_id.partial"
remote_write "$incoming/release.tar" < "$bundle/release.tar"
remote_write "$incoming/release.json" < "$bundle/release.json"
remote_write "$incoming/release_protocol.py" < "$SCRIPT_DIR/release_protocol.py"
remote_write "$incoming/deployment_guard.py" < "$SCRIPT_DIR/deployment_guard.py"

install_json="$(remote "${install_command[@]}" "$incoming/release_protocol.py" install \
    --bundle "$incoming" --releases-root "$REMOTE_ROOT/releases" \
    --bootstrap "$incoming/release_protocol.py")" \
    || die "VM verification or atomic release publish failed; incoming partial retained"
cleanup_json="$(remote "$REMOTE_PYTHON" "$incoming/release_protocol.py" \
    cleanup-incoming --release-id "$release_id")" \
    || die "release is published but verified incoming cleanup failed"

current_json=""
remote_proof_json=""
remote_proof_cleanup=""
if [[ "$development_release" -eq 0 ]]; then
    [[ "$(git -C "$LOCAL_WORKSPACE" branch --show-current)" == "main" ]] \
        || die "local checkout stopped being main during publication"
    [[ "$(git -C "$LOCAL_WORKSPACE" rev-parse HEAD)" == "$commit" ]] \
        || die "local HEAD moved during publication; refusing to promote a stale release"
    [[ -z "$(git -C "$LOCAL_WORKSPACE" status --porcelain=v1 --untracked-files=all)" ]] \
        || die "local worktree became dirty during publication; refusing to promote"
    remote_proof_file="$bundle/remote-main-proof.json"
    remote_proof_json="$("$PYTHON_BIN" "$SCRIPT_DIR/release_protocol.py" build-remote-proof \
        --repo "$LOCAL_WORKSPACE" --commit "$commit" --ref refs/heads/main \
        --expected-repository "$EXPECTED_REPOSITORY" --out "$remote_proof_file")" \
        || die "GitHub main moved or could not be rechecked; refusing to promote CURRENT.json"
    proof_attempt="$(date -u +%Y%m%dT%H%M%SZ)-$$-$RANDOM"
    remote_proof_path="$REMOTE_ROOT/releases/incoming/$release_id.$proof_attempt.remote-proof.json"
    installed_helper="$REMOTE_ROOT/releases/$release_id/CODE/scripts/remote/release_protocol.py"
    remote "$REMOTE_PYTHON" "$installed_helper" stage-proof \
        --out "$remote_proof_path" --releases-root "$REMOTE_ROOT/releases" \
        < "$remote_proof_file" \
        || die "could not exclusively stage remote proof; proof path: $remote_proof_path"
    current_json="$(remote "$REMOTE_PYTHON" \
        "$installed_helper" \
        set-current --release-id "$release_id" --releases-root "$REMOTE_ROOT/releases" \
        --remote-proof-file "$remote_proof_path")" \
        || die "release is installed but could not become the verified CURRENT.json target; proof retained at $remote_proof_path"
    remote_proof_cleanup="$(remote "$REMOTE_PYTHON" "$installed_helper" remove-proof \
        --path "$remote_proof_path" --releases-root "$REMOTE_ROOT/releases")" \
        || die "CURRENT was promoted but proof cleanup failed; proof retained at $remote_proof_path"
fi

printf 'release_id=%s\n' "$release_id"
printf 'source_git_commit=%s\n' "$commit"
printf 'publication_channel=%s\n' "$([[ "$development_release" -eq 0 ]] && echo canonical || echo development)"
printf 'remote_backup_status=%s\n' "$backup_status"
printf 'remote_install=%s\n' "$install_json"
printf 'remote_incoming=%s\n' "$cleanup_json"
[[ -z "$remote_proof_json" ]] || printf 'remote_main_proof=%s\n' "$remote_proof_json"
[[ -z "$remote_proof_cleanup" ]] || printf 'remote_proof_cleanup=%s\n' "$remote_proof_cleanup"
[[ -z "$current_json" ]] || printf 'current_release=%s\n' "$current_json"
