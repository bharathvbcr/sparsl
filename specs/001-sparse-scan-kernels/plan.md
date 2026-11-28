# Implementation Plan: 001 - Deterministic Sparse and Scan Kernels with Fail-Closed Backends

## 1. Technical Context

- **Language**: Rust 2021, `rust-version = "1.100"` in `Cargo.toml` (the single source of the floor; the CI `msrv` job reads it). Python is not used. Shaders are Metal Shading Language in `src/kernels/spmv.metal`; `build.rs` declares that file a build input so a stale kernel cannot survive an edit.
- **Crate layout** (`src/lib.rs`): `backend` (`Device`, `SparseOp`, availability, validation, CPU kernels, tolerance functions; `src/backend/mod.rs`), `backend::metal` (`pub(crate)`, `src/backend/metal.rs`), `backend::cuda` (declared, never available; `src/backend/cuda.rs`), `sparse` (`Csr`, `Csc`), `scan` (`State`, `assoc_scan*`), `spikes` (bitpacked spikes), `half` (binary16/bfloat16 as raw `u16`), `simd` (lane-shaped leak/integrate), `buffer` (SoA columns), `rng` (seeded ChaCha12), `time`.
- **Dependencies**: `rand 0.8`, `rand_chacha 0.3`, `rayon 1`; optional `objc2`, `objc2-foundation`, `objc2-metal` behind the `metal` feature; dev-dependency `proptest =1.6.0`. `.cargo/config.toml` sets a 3-day dependency cooldown for resolution.
- **Features**: default is CPU only; `metal` enables the Metal backend on macOS; `cuda` declares intent and changes nothing at runtime.
- **Persistence**: none. The only committed state besides source is the proptest regression corpus `tests/differential.proptest-regressions`.
- **Verification entry points**: `cargo test` and `cargo test --features metal` (`AGENTS.md`); `scripts/ci_local.sh` mirrors `.github/workflows/ci.yml` (jobs `test`, `lint`, `metal`, `metal-bench`, `msrv`, `soak`); `scripts/check_release_ready.sh` fails closed on version-triad drift and a dirty tree.
- **Navigation**: `.devcouncil/codeintel/devmap.sqlite` was fresh at authoring (`devmap status`: `is_fresh: true`, generation 13). Its `.metal` parse is partial (89 error regions in `src/kernels/spmv.metal`), so kernel call edges inside those regions may be absent from the graph.

## 2. Constitution Check & Complexity Tracking

Judged against the nine articles of DevCouncil's `constitution.md`. That document is DevCouncil-specific; sparsl has no principles document of its own beyond `AGENTS.md` ("Invariants a change must keep"), so no repo-local constitution was created.

| Article | Status | Compliance Details / Justification |
| :--- | :--- | :--- |
| **I: Library-First** | PASSED | sparsl is a library crate; it ships no binary. |
| **II: CLI as First-Class Consumer** | N/A | There is no CLI. The scriptable surfaces are `cargo` targets, the five `*_crossover` examples and `scripts/`. |
| **III: Test-First** | PASSED | `tests/golden.rs`, the sentinel-tail checks and the two-sided tolerance assertions were each added in response to a surviving mutation (`README.md`, "Mutation campaign"). Not re-verified commit by commit here. |
| **IV: Fail-Closed Gates** | PASSED | One availability gate in `Device::try_new`, one validation gate in `Device::prepare`, and a canary that fails a `metal` build that finds no Metal (`tests/differential.rs`). |
| **V: Single Source of Truth** | PASSED | `Cargo.toml` owns the MSRV and `scripts/check_release_ready.sh` checks the version triad. The README performance tables are the exception: they are historical copies with no committed source log (open task T-021). |
| **VI: Memory & Allocator Symmetry** | N/A | No cross-allocator FFI. Metal buffers are owned by objc2 refcounting; the `unsafe impl Send/Sync` surface is audited in `AGENTS.md`. |
| **VII: Simplicity Limit (<= 3 modules)** | PASSED | No new module is proposed; open work edits docs and one script. |
| **VIII: Anti-Abstraction** | PASSED | `AGENTS.md` forbids autotuning and requires the three-surface `unsafe` limit; the single `try_new` gate replaced per-backend error arms. |
| **IX: Observability & Auditability** | PASSED | Every `Device` and `SparseOp` reports `label()`; the benchmark harness prints revision, dirty state, host, device, load and sampling configuration (`examples/support/mod.rs`). There is no ledger. |

## 3. Complexity Tracking

*None for shipped work.* The open tasks in `tasks.md` correct stale documentation and add evidence; none adds a module or a dependency.
