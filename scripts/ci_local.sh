#!/usr/bin/env bash
# Local mirror of .github/workflows/ci.yml gates that can run on this machine.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> fmt"
cargo fmt --all --check

echo "==> clippy (cpu, then all features)"
cargo clippy --all-targets -- -D warnings
cargo clippy --all-features --all-targets -- -D warnings

echo "==> generated docs are up to date"
python3 scripts/sync_docs.py --check

echo "==> cargo-deny (licenses, advisories, bans, sources)"
if ! command -v cargo-deny >/dev/null 2>&1; then
  echo "error: cargo-deny is not installed; CI runs it." >&2
  echo "  install: cargo install cargo-deny --version 0.20.2 --locked" >&2
  exit 1
fi
cargo deny --manifest-path Cargo.toml --config deny.toml check

echo "==> semver gate version-comparison cases"
./scripts/test_check_semver_drift.sh

echo "==> test release (cpu, all targets + doc)"
cargo test --release --all-targets
cargo test --release --doc

echo "==> clippy + suite (metal, then metal with benchmark-only features)"
cargo clippy --features metal --all-targets -- -D warnings
cargo clippy --features metal,bench-hooks,accelerate --all-targets -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --features metal
MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  cargo test --features metal --release --all-targets -- --test-threads=1
MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  cargo test --features metal,bench-hooks,accelerate --release --all-targets -- --test-threads=1

echo "==> examples (metal)"
cargo run --release --features metal --example readme

# Local only: needs the `devcouncil` binary, which CI runners do not have, so this
# step has no counterpart in .github/workflows/ci.yml. It fails loudly if the binary is missing.
echo "==> specs (check-specs)"
devcouncil spec validate --all --strict

echo "==> release-ready gate (requires clean tree + version triad)"
if [[ -n "$(git status --porcelain)" ]]; then
  echo "note: skipping check_release_ready.sh while tree is dirty"
else
  ./scripts/check_release_ready.sh
fi

echo "ci:local OK"
