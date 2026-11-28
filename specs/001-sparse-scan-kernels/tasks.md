# Tasks: 001 - Deterministic Sparse and Scan Kernels with Fail-Closed Backends

## Phase 1: Honesty Gate and Validation (Shipped)
- [x] [T-001] [US1] Open a backend through one availability gate and verify the substrate that opened matches the request `src/backend/mod.rs` `tests/honesty.rs` tests: cargo test --release --test honesty
- [x] [T-002] [P] [US1] Declare `Backend::Cuda` and keep it permanently unavailable with the landing steps recorded `src/backend/cuda.rs`
- [x] [T-003] [US2] Validate connectivity against the column count before upload and re-validate on every prepare `src/backend/mod.rs` `src/sparse.rs` tests: cargo test --release --test stress
- [x] [T-004] [P] [US2] Keep the Metal module crate-private so `SparseOp` is the only route to a kernel `src/backend/mod.rs`

## Phase 2: Determinism and Tolerances (Shipped)
- [x] [T-005] [US3] Pin the CPU reference's output bits with a golden fingerprint `tests/golden.rs` tests: cargo test --release --test golden
- [x] [T-006] [P] [US3] Fuzz every available backend against the CPU reference with boundary and randomized shapes and a canary for a missing GPU `tests/differential.rs` `tests/differential.proptest-regressions` `tests/common` tests: cargo test --release --test differential
- [x] [T-007] [P] [US3] Derive and publish the cross-backend tolerance functions and assert both bounds of each `src/backend/mod.rs` `tests/comparison_guards.rs` tests: cargo test --release --test comparison_guards
- [x] [T-008] [P] [US3] Identify the Metal fused multiply-add contraction as the one cause of the elementwise gap `tests/fma_contraction.rs` tests: cargo test --release --test fma_contraction

## Phase 3: Operator Set (Shipped)
- [x] [T-009] [US4] Provide the CSR and CSC types with checked constructors and an overflow-safe reverse index `src/sparse.rs` `tests/transpose.rs` tests: cargo test --release --test transpose
- [x] [T-010] [P] [US4] Provide batched SpMM with a batch-minor layout and an `n_vec == 1` bit-identity to SpMV `src/backend/mod.rs` `tests/spmm.rs` tests: cargo test --release --test spmm
- [x] [T-011] [P] [US4] Provide bitpacked spike inputs exact against the dense encoding `src/spikes.rs` `tests/spikes_backend.rs` tests: cargo test --release --test spikes_backend
- [x] [T-012] [P] [US4] Provide binary16 and bfloat16 resident weights with f32 accumulation `src/half.rs` `tests/narrow_backend.rs` tests: cargo test --release --test narrow_backend
- [x] [T-013] [P] [US4] Provide resident tick-loop and recurrent fused steps `src/backend/mod.rs` `src/backend/metal.rs` `tests/wave3_usefulness.rs` tests: cargo test --release --test wave3_usefulness
- [x] [T-014] [P] [US4] Write the Metal kernels at three lane widths chosen once per operator, with the kernel file declared a build input `src/kernels/spmv.metal` `build.rs`

## Phase 4: Scan (Shipped)
- [x] [T-015] [US5] Provide the chunked CPU scan that left-folds to match the sequential scan bit for bit, and the Metal scan held to a tolerance `src/scan.rs` `src/backend/mod.rs` tests: cargo test --release --test scan_backend
- [x] [T-016] [P] [US5] Pin the `State` layout with a compile-time assertion and a field-order test `src/scan.rs` `tests/scan_backend.rs`

## Phase 5: Benchmark Harness and Gates (Shipped)
- [x] [T-017] [US6] Check every arm against an oracle before timing and print provenance, load and sampling configuration `examples/support/mod.rs` `examples/crossover.rs` `examples/scan_crossover.rs` `examples/narrow_crossover.rs` `examples/spike_crossover.rs` `examples/batch_crossover.rs`
- [x] [T-018] [P] [US1] Mirror the CI gates locally and fail closed on version-triad drift and a dirty tree before release `scripts/ci_local.sh` `scripts/check_release_ready.sh` `.github/workflows/ci.yml`
- [x] [T-019] [P] [US1] Keep the README program compiling on every check `examples/readme.rs` `src/lib.rs` tests: cargo test --release --doc
- [x] [T-020] [P] [US2] Bound Metal completion with a shared event, a 60-second deadline and process-wide quarantine `src/backend/metal.rs`

## Phase 6: Open Work Recorded in docs/limitations-and-known-issues.md
- [ ] [T-021] [US6] Commit a raw result file from the hardened crossover harness so a README table can cite a file instead of a retained memory (`README.md` states the logs are not checked in) `README.md` `docs/limitations-and-known-issues.md` `examples/support/mod.rs`
- [ ] [T-022] [P] [US1] Correct the stale `CHANGELOG.md` [Unreleased] text that still says the floor is 1.82 and add the missing entry for the bitpacked spike SpMV+LIF and resident recurrent steps `CHANGELOG.md`
- [ ] [T-023] [P] [US3] Correct the documentation drift listed in `docs/developer-guide.md` section 8: the cross-backend bit-identity claim for packed spikes, the retained-buffer recovery wording, the `st-gate` and gradient-mask claims and the unrunnable mutation-campaign claim `README.md` `AGENTS.md` `src/spikes.rs` `docs/developer-guide.md`
- [ ] [T-024] [P] [US1] Land a CUDA backend only after the five recorded steps and a passing `tests/differential.rs` against it; not started `src/backend/cuda.rs` `tests/differential.rs`
