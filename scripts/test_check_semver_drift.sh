#!/usr/bin/env bash
# Unit cases for version_gt in scripts/check_semver_drift.sh, including the
# `X.Y.Z-dev` versions main may carry between releases (scripts/check_release_ready.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="${1:-$ROOT/scripts/check_semver_drift.sh}"

definition="$(sed -n '/^version_gt()/,/^}/p' "$SCRIPT")"
if [[ -z "$definition" ]]; then
  echo "error: version_gt not found in $SCRIPT" >&2
  exit 1
fi
eval "$definition"

fail=0
check() {
  local want="$1" a="$2" b="$3" got
  if ( version_gt "$a" "$b" ); then got=gt; else got=not; fi
  if [[ "$got" == "$want" ]]; then
    echo "ok   $a vs $b -> $got"
  else
    echo "FAIL $a vs $b -> $got (want $want)" >&2
    fail=1
  fi
}

check gt  0.4.0     0.3.0
check not 0.3.0     0.4.0
check not 0.4.0     0.4.0
check gt  0.10.0    0.9.9
check gt  0.4.1-dev 0.4.0
check not 0.4.0-dev 0.4.0
check gt  0.4.0     0.4.0-dev
check not 0.4.0-dev 0.4.0-dev
check not 0.4.x     0.4.0

exit "$fail"
