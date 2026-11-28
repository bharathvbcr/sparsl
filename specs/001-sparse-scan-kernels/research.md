# Technical Research & Alternatives

## 1. Options Evaluated

Each decision below is recorded in the repository; the source is cited so it can be re-read.

- **One availability gate versus a gate per backend.** An earlier version gave each backend its own error arm. A mutation replacing one arm's `Err` with a CPU fallback passed the whole suite, because on a machine where Metal works that arm is unreachable. The branch was removed rather than covered; `Device::try_new` is now the single gate and then checks that the opened substrate matches the request (`README.md`, "The honesty invariant"; `src/backend/mod.rs`).
- **`objc2-metal` versus the gfx-rs `metal` crate.** The gfx-rs line pulled `block 0.1.6`, which is unmaintained and trips a future-incompatibility lint. sparsl uses `objc2-metal`, which tessl already used, so the two crates share one binding stack (`Cargo.toml` comment on the target-specific dependencies).
- **Weights owned by the operator versus passed per call.** A per-call weights argument forced a host-to-device copy before every dispatch; moving weights onto the operator and replacing them with `set_weights` removed it (`src/backend/mod.rs` doc on `prepare`; `README.md`).
- **Chunked CPU scan.** The CPU scan left-folds inside chunks so it matches the sequential scan bit for bit, at the cost of roughly twice the combines. The crate records that no CPU crossover was reproduced and that it buys the property, not speed (`src/scan.rs` module comment).
- **Metal scan.** A two-level Hillis-Steele scan that reassociates; it is genuinely parallel and is not bit-identical to the CPU arms. It ships so that `Backend::Metal` can run every operation rather than falling back under a GPU label (`README.md`, "The prefix scan is slower on Metal").
- **Three Metal lane widths per line (1, 8, 32), chosen once from the operator's mean line length** in `RowKernel::for_shape` (`src/backend/metal.rs`). The README records a measured sweep behind the thresholds; see Unverified below for why the figures are not repeated here.
- **Bounded Metal completion.** Command buffers signal a monotonic `MTLSharedEvent`; the host waits at most 60 seconds, then quarantines Metal process-wide rather than reuse buffers a stalled GPU job may still touch (`src/backend/metal.rs`, `README.md` "Bounded Metal completion").
- **Dependency policy.** Three runtime dependencies plus the optional objc2 trio; no new dependency is proposed. `proptest` is pinned `=1.6.0`; lifting the pin is a dependency bump left for a separate owner decision (`CHANGELOG.md`, `Cargo.toml`).

## 2. Benchmarks & Memory Impact

No benchmark result file is committed in this repository, so this specification states no performance number and sets no performance requirement.

- `README.md` ("Performance" and the crossover sections) states that its tables are "retained historical measurements" whose raw logs are not checked in. `docs/limitations-and-known-issues.md` section 3 repeats that and warns that the tables show direction, not routing thresholds.
- The five harnesses (`examples/crossover.rs`, `scan_crossover.rs`, `narrow_crossover.rs`, `spike_crossover.rs`, `batch_crossover.rs`, with shared code in `examples/support/mod.rs`) require `--features metal`, check every arm against an oracle, run paired order-alternating rounds, and print provenance. They are the source of truth if a number is needed; sampling is tuned with `SPARSL_BENCH_WARMUP_ROUNDS`, `SPARSL_BENCH_ROUNDS` and `SPARSL_BENCH_ITERS`.
- Memory: the Metal operator holds connectivity, weights and sentinel-tailed scratch resident; a binary16/bfloat16 operator keeps both the compact buffer and an f32 mirror, so the 2-byte weight width is not the resident footprint (`README.md`, "narrow weights buy less than the arithmetic suggests"; `src/backend/mod.rs` `WeightPrecision`).

## 3. Test Evidence Gathered While Authoring

- 2026-11-28, macOS, `cargo test --release --all-targets` with no features: 152 passed, 0 failed, 0 ignored. Per-suite counts are in `spec.md` SC-001. The run produced the git-ignored `target/` directory only.
- `rg -uu -n '#\[ignore'` and `rg -uu -n 'TODO|FIXME'` over source were recorded as empty in `docs/limitations-and-known-issues.md` section 4 (2026-11-22); not repeated here.

## 4. Unverified

- The Metal half of the suite (`cargo test --features metal`, shader validation) was not run during authoring, so every Metal claim in the specification rests on source reading and on `docs/` pages, not on a test result from this session.
- `scripts/ci_local.sh` was not run end to end.
- All README performance figures, including the lane-width sweep, the SpMM batch table and the crossover tables, were not reproduced. They carry no committed log.
- The "20-case mutation campaign" is a record in `README.md`; no harness for it is in the tree (`docs/limitations-and-known-issues.md` section 4), so it cannot be rerun and is not asserted as a gate here.
- `AGENTS.md` and `README.md` say sparsl provides sparse gradient masking, dynamic recompute maps and event gating (`st-gate`) for ojas. `docs/developer-guide.md` section 8 records that no such symbol exists in `src/`. This specification therefore does not claim those features.
- Whether the published crates.io 0.3.0 matches this checkout was not queried.
- GitPulse/Waylode board state for sparsl was not queried; `.devcouncil/` is git-ignored and was not read.
