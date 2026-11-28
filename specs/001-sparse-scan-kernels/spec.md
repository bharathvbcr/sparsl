# Feature: 001 - Deterministic Sparse and Scan Kernels with Fail-Closed Backends

**Status**: Active Specification | **Canonical Owner**: sparsl (`github.com/bharathvbcr/sparsl`, crate `sparsl` 0.3.0) | **Implementation State**: Shipped for the CPU backends and the Metal backend; `Backend::Cuda` is declared and permanently unavailable; documentation and benchmark-evidence debts are open (Phase 6 of `tasks.md`).

## 1. Problem Statement & Motivation

sparsl is the sparse-computing extension of ojas and the sparse counterpart of tessl (`AGENTS.md`, "Role & Architecture"). It holds small kernels: CSR/CSC connectivity, sparse matrix-vector and matrix-matrix products, a leaky integrate-and-fire (LIF) update, bitpacked spike inputs, an affine prefix scan, structure-of-arrays columns and a seeded RNG (`src/lib.rs`, `README.md`).

The crate exists to hold two properties that the code it was extracted from did not have (`README.md`, "The honesty invariant"; `docs/developer-guide.md` section 1):

1. A backend handle cannot lie about where work ran. The original harness carried a `use_gpu: bool` that no dispatch path read, so "GPU" benchmarks timed CPU code and reported speedups of about 1.00x as real results.
2. Results are reproducible bit for bit within a backend, and the crate states, with derived error bounds, that they are not bit-identical across backends.

Failure modes this specification prevents: an unavailable backend silently falling back to CPU under a GPU label; an out-of-range column index reaching a GPU kernel that indexes `x[col[i]]` unchecked; a cross-backend comparison written with `==` or a literal epsilon; a tolerance widened until a test passes; a benchmark table whose arms are the same substrate.

This specification describes the library as it ships (commit `3585b3e` on `main`, verified clean at authoring) plus the open work recorded in `docs/limitations-and-known-issues.md` and `CHANGELOG.md`. It does not specify the dense framework (ojas owns it) or dense GEMM (tessl owns it).

## 2. User Stories & Acceptance Scenarios

### US1: A backend handle names the substrate that executed (Priority: P1)

As a caller choosing between CPU and GPU, I get a `Device` only for a backend that can run, and `label()` reports what ran, so a benchmark or report can never print CPU timings under a GPU heading.

**Acceptance Scenarios**:
- **Scenario 1: An unavailable backend is refused with a reason**
  - **Given** a build without the `metal` feature, or the declared-but-unavailable `Backend::Cuda`
  - **When** the caller calls `Device::try_new` for that backend
  - **Then** it returns `BackendUnavailable` carrying the reason, the backend is absent from `available_backends()`, and no CPU fallback exists (`src/backend/mod.rs`, `src/backend/cuda.rs`; `tests/honesty.rs`).
- **Scenario 2: The label matches the executing substrate**
  - **Given** a `Device` for each available backend
  - **When** the caller reads `Device::label()` and `SparseOp::label()`
  - **Then** each label names the substrate that opened, and distinct backends carry distinct labels (`tests/honesty.rs`, `device_label_names_the_executing_substrate` as recorded in `docs/developer-guide.md` section 2.2).

### US2: A sparse plan is validated once and no kernel sees an unvalidated index (Priority: P1)

As a caller preparing a sparse operator, I get a `SparsePlanError` for malformed connectivity before any byte is uploaded, so the GPU kernels may index without a per-element range check.

**Acceptance Scenarios**:
- **Scenario 1: Malformed CSR is rejected at prepare**
  - **Given** a CSR with a non-zero start, a non-monotonic `row_ptr`, an out-of-range column, an unsorted row, an `ncols` mismatch or a size that does not fit `u32`
  - **When** the caller calls `Device::prepare` (or a `prepare_*` variant)
  - **Then** the matching `SparsePlanError` variant is returned and no operator exists (`validate_csr` in `src/backend/mod.rs`; `tests/stress.rs`).
- **Scenario 2: The Metal module cannot be reached around the gate**
  - **Given** the `backend::metal` module trusts its shape argument
  - **When** a downstream crate looks for a public path to a sparse kernel
  - **Then** the module is `pub(crate)` and `SparseOp` is the only route, as recorded at `src/backend/mod.rs:33-46` after an audit reached an out-of-bounds device read from safe caller code.

### US3: Same backend, same bits; across backends, a derived tolerance (Priority: P1)

As a researcher replaying a simulation, I can rely on byte-identical output from the same backend and seed, and I compare CPU against GPU only through the published tolerance functions.

**Acceptance Scenarios**:
- **Scenario 1: CPU parallel equals CPU sequential bitwise**
  - **Given** a fixed-seed multi-operation campaign
  - **When** it runs on `CpuSequential` and `CpuParallel`
  - **Then** the outputs are bit-identical, not merely close (`tests/honesty.rs`; chunked scan against sequential in the unit test `chunked_matches_sequential_exactly`, `src/scan.rs`).
- **Scenario 2: The reference's output bits are pinned**
  - **Given** the CPU reference
  - **When** the golden fingerprint test runs
  - **Then** any change to summation order, iteration order, the RNG or the LIF update moves the fingerprint and fails the test (`tests/golden.rs`).
- **Scenario 3: Cross-backend differences are explained and bounded**
  - **Given** every available backend and randomized and boundary shapes (31/32/33, 255/256/257, zero-row, zero-edge, single-row)
  - **When** the differential suite compares each backend with the CPU reference
  - **Then** agreement is within `tolerance_for_spmv`, `_f16`, `_bf16`, `_narrow`, `tolerance_for_elementwise` or `tolerance_for_scan`, spike flips are allowed only inside the tolerance band, and the Metal fused multiply-add contraction is pinned by `tests/fma_contraction.rs` (`tests/differential.rs`, `tests/comparison_guards.rs`).

### US4: The operator set covers forward, transposed, batched, spike and narrow-weight products (Priority: P2)

As a learning-rule or event-simulation author, I can run `y += A*x`, `y += A^T*x`, `Y += A*X`, packed-spike products, fused SpMV+LIF steps and binary16/bfloat16-weight operators from one prepared operator.

**Acceptance Scenarios**:
- **Scenario 1: Transposed and batched products satisfy their definitions**
  - **Given** an operator built with `Device::prepare_with_transpose`
  - **When** `spmv_t` and `spmm` run
  - **Then** the inner-product identity `<A*x, y> == <x, A^T*y>` holds, `spmm` with `n_vec == 1` is bit-identical to `spmv` on the same backend, and an operator without a reverse index returns `OpError::TransposeNotPrepared` (`tests/transpose.rs`, `tests/spmm.rs`).
- **Scenario 2: Packed spikes are exact against the dense encoding**
  - **Given** spikes packed 32 per `u32`
  - **When** `spmv_spikes` runs on a backend
  - **Then** it is bit-identical to `spmv` over the same spikes expanded to 0.0/1.0 on that backend (`tests/spikes_backend.rs`).
- **Scenario 3: Narrow weights quantise once and accumulate in f32**
  - **Given** `prepare_f16` or `prepare_bf16`
  - **When** `spmv` runs
  - **Then** the result is within the format-specific tolerance of the unquantised answer (`tests/narrow_backend.rs`).

### US5: The affine prefix scan is bit-exact on CPU and honest about Metal (Priority: P2)

As a caller scanning a linear recurrence, I get a CPU scan that is bit-identical to the sequential left fold, and a Metal scan whose documented, tested contract is a tolerance because it reassociates.

**Acceptance Scenarios**:
- **Scenario 1: Exact integer prefixes catch a misapplied block offset**
  - **Given** maps with `a = 1, b = 1` and `a = 2, b = 0`
  - **When** `Device::assoc_scan` runs on each substrate
  - **Then** the prefixes equal `i + 1` and `2^(i+1)` exactly, and the `State` layout (`repr(C)`) is pinned by a compile-time assertion and by `state_layout_matches_flat_f32` (`src/scan.rs`, `tests/scan_backend.rs`).

### US6: A benchmark states its provenance and cannot compare identical substrates (Priority: P3)

As a maintainer choosing a dispatch threshold, I rerun a crossover example that checks every arm against an oracle before timing and prints revision, host, device, load and sampling configuration.

**Acceptance Scenarios**:
- **Scenario 1: A harness refuses to time a wrong kernel**
  - **Given** one of the five `*_crossover` examples built with `--features metal`
  - **When** it starts
  - **Then** each arm is first checked against an independent oracle (bit-exact on CPU, within the public bound on GPU) and only then sampled in paired, order-alternating rounds (`examples/support/mod.rs`, `examples/crossover.rs`, `examples/scan_crossover.rs`, `examples/narrow_crossover.rs`, `examples/spike_crossover.rs`, `examples/batch_crossover.rs`).

## 3. Success Metrics & Testability Criteria

- **SC-001**: `cargo test --release --all-targets` passes on a CPU-only build. Run during authoring on 2026-11-28 (macOS, no `metal` feature): 152 tests passed, 0 failed, 0 ignored (64 in-crate, 6 `comparison_guards`, 10 `differential`, 2 `fma_contraction`, 2 `golden`, 6 `honesty`, 5 `narrow_backend`, 13 `scan_backend`, 8 `spikes_backend`, 10 `spmm`, 17 `stress`, 7 `transpose`, 2 `wave3_usefulness`).
- **SC-002**: `scripts/ci_local.sh` is the single local gate and mirrors `.github/workflows/ci.yml` (fmt, clippy, release tests, doctests, then the Metal pass with Metal shader validation and `--test-threads=1`). It was not run during authoring; its Metal half was not exercised.
- **SC-003**: The differential suite iterates `available_backends()`, so a CPU-only run has no GPU arm; the canary test `the_suite_actually_has_something_to_test` fails a `metal` build on macOS that finds no Metal (`tests/differential.rs`). A CPU-only pass is therefore not evidence about Metal.
- **SC-004**: `rg -n 'unsafe' src` finds only the three surfaces enumerated in `AGENTS.md`; a fourth requires a SAFETY comment. This crate does not set `#![forbid(unsafe_code)]`.
- **SC-005**: No performance figure in this specification is a requirement. The README's tables are retained historical measurements whose raw logs are not committed, so none is restated here (see `research.md`).
- **SC-006**: `devcouncil spec validate --all --strict`, run from the repository root, exits zero (the repo has no Makefile; the command is wired into `scripts/ci_local.sh`).

## 4. Edge Cases & Exclusions

- **Exclusion**: `Backend::Cuda` is not implemented and must not be made available before `tests/differential.rs` passes against it (`src/backend/cuda.rs`).
- **Exclusion**: Dense tensors, autograd, optimizer state and model parameters belong in ojas (`AGENTS.md`).
- **Exclusion**: The scan parallelises only the linear sub-threshold recurrence; a spike reset is a sequential barrier the caller splits on (`src/scan.rs`).
- **Edge case**: A stalled Metal command buffer (non-terminal after 60 seconds) quarantines Metal process-wide; `Backend::unavailable_reason` reports it and `Device::reset_metal` clears it when safe (`src/backend/metal.rs`, `src/backend/mod.rs`).
- **Edge case**: Recurrent fused steps require a square operator; Metal fuses at most 256 ticks per command buffer (`docs/limitations-and-known-issues.md` section 1).
- **Edge case**: Plan sizes are bounded by `u32` (`SparsePlanError::TooLarge`); `Csr::from_adjacency` panics rather than wrap on overflow.
- **Exclusion**: Non-conforming payloads are rejected at the boundary: lengths, overflowing `ncols * n_vec` and non-finite LIF parameters return typed errors (`OpError`, `LifParamsError`).
