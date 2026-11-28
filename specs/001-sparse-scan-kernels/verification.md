# Verification Plan: 001 - Deterministic Sparse and Scan Kernels with Fail-Closed Backends

## Deterministic Verification Matrix

| Check | Command | Expected Outcome | Run during authoring |
| :--- | :--- | :--- | :--- |
| Spec schema and strictness | `devcouncil spec validate 001-sparse-scan-kernels --strict --json --project-root /Users/bharath/Code/research/sparsl` | `valid: true`, no blocking findings | yes, see `specs/README.md` |
| CPU suite | `cargo test --release --all-targets --manifest-path /Users/bharath/Code/research/sparsl/Cargo.toml` | all tests pass | yes, 152 passed, 0 failed, 0 ignored (2026-11-28) |
| Honesty invariant | `cargo test --release --test honesty` | 6 tests pass | yes, as part of the CPU suite |
| Golden fingerprint | `cargo test --release --test golden` | 2 tests pass | yes, as part of the CPU suite |
| Differential, CPU arms only | `cargo test --release --test differential` | 10 tests pass; no GPU arm without `--features metal` | yes, as part of the CPU suite |
| Doctests | `cargo test --release --doc` | pass | no |
| Metal suite with shader validation | `MTL_SHADER_VALIDATION=1 cargo test --features metal --release --all-targets -- --test-threads=1` | pass; the canary fails if Metal is missing | no |
| Lint | `cargo clippy --all-targets -- -D warnings` and `cargo fmt --all --check` | clean | no |
| Release-ready gate | `scripts/check_release_ready.sh` | exit 0 on a clean tree with the version triad in step | no |
| Oracle parity before timing | `cargo run --release --features metal --example crossover` | each arm matches its oracle before sampling begins | no |
| Spec gate | `devcouncil spec validate --all --strict` from the repo root (wired into `scripts/ci_local.sh`) | exit 0 | see `specs/README.md` |

## Parity and Benchmark Evidence

- **Reference oracles**: the CPU sequential backend is the determinism reference for every product; `assoc_scan_sequential` is the scan reference; an independent scalar oracle inside `examples/support/mod.rs` backs each crossover harness. The cross-backend bounds are the `tolerance_for_*` functions in `src/backend/mod.rs`.
- **Committed benchmarks**: none. The repository commits no benchmark result file, so no performance claim is part of this specification and none is verified here.

## Not Verified Here

- Every Metal path: no `--features metal` test, shader-validation run or crossover example was executed during authoring.
- `scripts/ci_local.sh` and the CI jobs `metal`, `metal-bench`, `msrv` and `soak` were not run, and their latest results on GitHub were not queried.
- The README performance tables and the 20-case mutation campaign cannot be reproduced from the tree (no log, no mutation harness).
