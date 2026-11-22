# sparsl limitations and known issues

_Read at sparsl 27f0500 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

Each item names its source and date. Dates are the date of the source (a commit, a CHANGELOG entry or a report), because the code itself carries no date. Where no date exists the entry says so. "(unverified)" marks something that could not be checked from this checkout.

## 1. Backend limits

| Limit | What happens | Source |
|---|---|---|
| **CUDA is declared but unavailable.** | `Backend::Cuda` exists in the enum so reports can name it. `Device::try_new(Backend::Cuda)` always returns `BackendUnavailable`, and `available_backends()` omits it. The `cuda` Cargo feature is empty and changes nothing at runtime. No dispatch exists because none could be compiled or verified on Apple silicon. | `src/backend/cuda.rs:1-21`, `:47`; `Cargo.toml:41-45`; `tests/honesty.rs:20`. Undated in code. |
| **Metal is the only GPU backend.** | Requires macOS, `--features metal` and a real device at runtime. Otherwise `Backend::Metal` reports "built without the `metal` cargo feature" or "Metal is only available on macOS". | `src/backend/mod.rs:120-132`. |
| **sparsl's Metal side uses Metal 3 queues.** | It does not share a queue with tessl (Metal 4). Cross-crate ordering is by `MTLSharedEvent` wait and signal only. | `src/backend/metal.rs:16-20`. |
| **One Metal operator serialises its own dispatches.** | Scratch buffers sit behind a `Mutex`. Different operators run in parallel; two threads on one operator do not. | `src/backend/metal.rs:30-34`. |
| **A stalled Metal command quarantines Metal process-wide.** | A command buffer still non-terminal after 60 s is retained, the process-wide Metal backend is quarantined, and later Metal prepare and mutation calls are refused with a reason that `Backend::unavailable_reason` reports. Metal exposes no cancellation, so an in-process timer cannot pre-empt an opaque `commit()`; this is not a wall-clock bound on a driver deadlock. `Device::reset_metal` clears quarantine only when no admission permits are outstanding and every timed-out buffer has reached a terminal status; otherwise it returns `MetalResetError`. Workloads needing more than 60 s per command must be chunked. | `src/backend/metal.rs:346-355`, `:488-495`, `:524-571`; `src/backend/mod.rs:825-831`; `README.md:617-647`. |
| **Plan sizes are bounded by `u32`.** | Shapes that do not fit the `u32` indices of the GPU kernels return `SparsePlanError::TooLarge`. `Csr` offsets are `u32`, so `from_adjacency` panics rather than wrap on overflow. | `src/backend/mod.rs:296-297`, `:2172`; `src/sparse.rs:128-134`. |
| **Rows must be sorted.** | Column indices within a row must be non-decreasing. `Device::prepare` rejects an unsorted CSR even if it was built with `from_parts_unchecked`. | `src/sparse.rs:3-6`, `src/backend/mod.rs:292-293`, `CHANGELOG.md:44-46` (0.3.0, 2026-09-18). |
| **Recurrent fused steps need a square operator.** | `fused_spmv_spikes_lif_recurrent_steps` checks `nrows == ncols`. On Metal it fuses at most 256 ticks per command buffer and chunks beyond that. | `src/backend/mod.rs:1883-1894`, `src/backend/metal.rs:2077-2089`. |

## 2. Numerics

### 2.1 Cross-backend agreement is a tolerance, not bit equality

Bit-reproducibility holds within a backend only (`src/lib.rs:16-18`). CPU and Metal differ in the last ulps because of reduction order and because Metal contracts `v * decay + current` into one `fma` (`src/backend/mod.rs:505-532`, `tests/fma_contraction.rs:1-17`). A membrane within one ulp of `theta` can spike on one substrate and not on the other. Tests may allow spike flips only inside the tolerance band (`README.md:326`).

Exact on the same backend: `spmv_spikes` against `spmv` on expanded spikes (`src/backend/mod.rs:1442-1448`) and `spmm` with `n_vec == 1` against `spmv` (`:1525-1527`). CPU and Metal agree bitwise on `spmv_spikes` only for shapes on Metal's one-lane tier; `tests/spikes_backend.rs:239-245` says the 8- and 32-lane tiers fold with a butterfly and would not match. `src/spikes.rs:22-28` states the cross-backend claim without that condition.

The scan differs by algorithm, not just by rounding: CPU arms left-fold; Metal reassociates and cannot be bit-identical to a sequential fold (`src/backend/mod.rs:1143-1164`, `:730-737`). Use the functions in [developer-guide.md section 5.2](developer-guide.md#52-cross-backend-tolerance-functions). Their model assumes finite f32 inputs and no overflow (`src/backend/mod.rs:754-759`).

### 2.2 f16 is raw u16 bits

Rust's `f16` is still unstable on rustc 1.100.0 (E0658, as recorded in the source), so binary16 is carried as `u16` bits and converted explicitly (`src/half.rs:11-14`). Raising the MSRV from 1.82 to 1.100 on 2026-11-12 therefore removed nothing here (`CHANGELOG.md:15-17`, `AGENTS.md:69-70`). There is no `f16` type in the public API; callers pass `f32` weights and the crate quantises them (`src/backend/mod.rs:1023`).

Related range limits:

- binary16 overflow above 65504 becomes infinity, not the maximum finite value (`src/half.rs:42`, test `:317`).
- bfloat16 is not overflow-proof: the top roughly 0.2% of positive f32, including `f32::MAX`, rounds to infinity (`src/half.rs:6-9`).
- Nothing accumulates in 16 bits. A 500-term binary16 row sum would carry about 24% relative error (`src/half.rs:16-23`).

### 2.3 Narrow weights are a modest, partial win

Only plain `spmv` (and one-vector `spmm`) reads the compact 2-byte Metal buffer. `spmm`, `spmv_t`, `spmv_spikes` and `fused_spmv_lif` read a widened f32 mirror, so the operator's resident footprint is not halved (`src/backend/mod.rs:578-583`). Traffic per non-zero goes from 8 to 6 bytes, a ceiling of 1.33x (`:984-988`, `README.md:461`). Historical measured gains were 1.02 to 1.35x, the top endpoint a noisy two-pass result (`README.md:391-396`, `:463-467`; see section 3 for how to read these).

### 2.4 Other numeric edges

- The scan only parallelises the linear sub-threshold recurrence. A spike reset is a sequential barrier; callers must split on resets (`src/scan.rs:3-11`).
- `simd_leak_integrate` and `scalar_leak_integrate` panic (assert) when `dt` exceeds 2^24, because larger ticks are not exact in f32. They also refuse `tau` of zero or non-finite (`assert_tau_entries`, `src/simd.rs:80-89`; the dt check is `:91-100`, tests `:194-221`).
- `LANES = 8` is not backed by a benchmark in this crate; the source says to measure on your target before changing it (`src/simd.rs:18-21`).

## 3. Crossover sizes: where the GPU loses

**Read this section as evidence about direction, not as routing thresholds.** The README states that its performance tables are retained historical measurements, not output of the current hardened harness, and that their raw logs are not checked in (`README.md:384-389`). The README also says to rerun the examples from a clean checkout under acceptable load before choosing a dispatch threshold (`README.md:388-389`, `:426-427`). No benchmark was run for this page.

Commands (all in `Cargo.toml:93-112` with `required-features = ["metal"]`, and listed in the CI `metal-bench` job):

```sh
cargo run --release --features metal --example crossover          # SpMV, CPU seq / CPU par / Metal
cargo run --release --features metal --example scan_crossover
cargo run --release --features metal --example narrow_crossover
cargo run --release --features metal --example spike_crossover
cargo run --release --features metal --example batch_crossover
```

Sampling is tuned with `SPARSL_BENCH_WARMUP_ROUNDS`, `SPARSL_BENCH_ROUNDS` (must be even) and `SPARSL_BENCH_ITERS` (`examples/support/mod.rs:25-37`, `:410`). `scan_crossover` also reads `SPARSL_BENCH_SCAN_SIZES` and `SPARSL_BENCH_CPU_ONLY=1` (`examples/scan_crossover.rs` header). The `metal-bench` CI job runs them only when the repository variable `HAS_METAL_RUNNER` is `true` (`.github/workflows/ci.yml:131-137`); whether that variable is set was not checked (unverified).

| Operation | What the recorded evidence says | Source and provenance |
|---|---|---|
| **Single-vector SpMV, small** | At 1,000 rows and 50K non-zeros the sequential CPU arm beat both rayon and Metal (0.022 ms against 0.109 and 0.187). Neither parallel substrate earned its dispatch overhead. | `README.md:402-404`, `:424-425`. Apple M5 Pro, 5% density, historical two-pass run. Table first committed 2026-08-30 (`git log -S`); measurement date not recorded. |
| **Single-vector SpMV, middle** | Rayon won at 10,000 rows (0.388 ms against 0.491 on Metal). The README notes the 10,000-row ordering was inside the noise (spread 1.24 to 1.66). | `README.md:406`, `:419-420`. Same run. |
| **Single-vector SpMV, large** | Metal measured ahead at 20M non-zeros (1.007 ms against 1.239 rayon), "not large" and with no universal crossover established. | `README.md:407`, `:398`, `:422-427`. Same run. |
| **Prefix scan** | Metal lost to the sequential CPU fold at every size measured. A hardened paired run gave median CPU-sequential/Metal speedups of 0.23x, 0.33x, 0.56x and 0.48x at 64K, 256K, 1M and 4M elements. Several CPU arms had high spread, so the direction is better supported than any one latency. | `README.md:516-551`, `src/scan.rs:41-48`, `src/backend/mod.rs:1166-1175`. Apple M5 Pro. The 0.13x-and-up table was first committed 2026-08-31 and the hardened ratios 2026-09-05 (`git log -S`); measurement dates not recorded. |
| **Chunked CPU scan vs sequential** | No CPU crossover reproduced from 257 to 8M elements. It costs about 2n combines to replace n, to buy bit-identity. | `src/scan.rs:15-32`. Apple M5 Pro; date not recorded. |
| **Narrow weights** | 1.02 to 1.35x over f32 on plain Metal SpMV across three historical two-pass runs. | `README.md:431-437`. First committed 2026-08-31; measurement date not recorded. |
| **Packed spikes** | 0.90 to 1.07x at 10,000 cells (a loss to parity), 1.30 to 1.48x at 50,000. No small-vector win. | `README.md:479-483`. First committed 2026-08-31; measurement date not recorded. |
| **SpMM vs repeated SpMV on the same backend** | 8.4 to 22.5x for the cases listed, on Metal. This is a same-backend ratio, not a CPU-versus-GPU one. Cross-backend SpMM numbers are deliberately absent because the earlier run had load average 49. | `README.md:258-277`. First committed 2026-08-31, edited 2026-09-05; measurement date not recorded. |
| **0.3.0 spot checks** | Metal SpMV at n=20k, 20M non-zeros: 1.337 ms before, 1.279 ms after. Rayon n=20k: 1.090 before, 1.169 after (+7%). Host load was elevated; treat plus or minus 10% as noise. | `CHANGELOG.md:69-83`, Apple M5 Pro, 2026-09-18. |

Two statements in the source disagree and are not reconciled here. The `spmm` doc says Metal "does not overtake the rayon arm until roughly 20M non-zeros" for single-vector SpMV (`src/backend/mod.rs:1519-1523`), while the README crossover table has Metal marginally ahead at 5,000 rows and 1.25M non-zeros (0.239 against 0.278, `README.md:405`). The README itself flags that table as historical and noisy. Treat the doc comment as the conservative reading.

## 4. Testing and verification gaps

- **The mutation campaign is a record, not a re-runnable check.** The README reports 20 injected defects, four survived, all four fixed (`README.md:649-660`). No harness or configuration is in the tree: an uncapped `rg -uu -l -i 'mutant|mutation'` on 2026-11-22 matched only prose, `build.rs`, `ci.yml:31`, one proptest seed recorded during the campaign (`tests/differential.proptest-regressions:7-12`) and a DevCouncil graph file. The fixes it prompted are visible in code (sentinel tails, golden suite, the single `try_new` gate).
- **CPU-only runs have no GPU arm.** The differential suite iterates `available_backends()`. The canary test `the_suite_actually_has_something_to_test` fails a `metal` build on macOS that finds no Metal, but a plain `cargo test` silently covers CPU only (`tests/differential.rs:19-40`).
- **The per-push fuzz is small.** Default 48 cases, bounded `1..=1_000_000` through `PROPTEST_CASES`; the nightly soak runs 50,000 (`tests/differential.rs:272-273`, `.github/workflows/ci.yml` job `soak`).
- **`#[ignore]` tests: none.** `rg -uu -n '#\[ignore'` over `src/`, `tests/` and `examples/` (excluding `target*` and `.git`) found nothing on 2026-11-22. `rg -uu -n 'TODO|FIXME'` over `src/`, `tests/`, `examples/`, `scripts/`, `.github/` and `build.rs` found nothing either.
- **`proptest` is pinned to `=1.6.0`.** The original reason (Cargo 1.82 could not parse a newer WASI manifest) no longer applies; lifting the pin is a dependency bump left for a separate owner decision (`Cargo.toml:86-91`, `CHANGELOG.md:17-19`).
- **`unsafe` is audited, not forbidden.** Three surfaces; see [developer-guide.md section 5.4](developer-guide.md#54-unsafe-surface). Soundness of the CPU sites depends on `parallel_line_partitions` returning disjoint ranges (`AGENTS.md:41-49`).

## 5. Open items from the project's own records

| Item | Source and date | State on 2026-11-22 |
|---|---|---|
| `CHANGELOG.md` [Unreleased] does not mention the bitpacked spike SpMV+LIF and resident recurrent steps added in `1dac28a`. | `CHANGELOG.md:7-28`; commit message of `1dac28a`. `git log v0.3.0..HEAD` lists 15 commits (v0.3.0 is dated 2026-09-18). | Open. `rg` for `recurrent` and `fused_spmv_spikes` in the CHANGELOG finds no entry for them. |
| [Unreleased] second bullet still says `rust-version = "1.82"` "is correct and stays". | `CHANGELOG.md:21-23`, superseded by `CHANGELOG.md:11` (owner decision 2026-11-12). | Stale text. `Cargo.toml:5` is 1.100. |
| `main` was 6 commits ahead of `origin/main`, not pushed. | `BRANCH_REPORT.md:4`, `:105` (2026-11-05). | `git rev-list --count origin/main..HEAD` now prints 1 (2026-11-22), so the rest was pushed (inferred); `27f0500` is the one local commit not on `origin/main`. |
| `origin/fix/msrv-job-reads-manifest` was kept because deleting it needs a push. | `BRANCH_REPORT.md:107` (2026-11-05). | Still present (`git branch -r`, 2026-11-22). |
| Branch consolidation was not reviewed by Fable or Opus because Claude Code was logged out; an independent read-only review accepted it. | `BRANCH_REPORT.md:8` (2026-11-05). | Historical. |
| The DevMap index was stale after the 2026-11-05 commits (generation 8, `is_fresh: false`). GitPulse reported `ahead` as 0 while git said 6. | `BRANCH_REPORT.md:10`, `:121` (2026-11-05). | Not rechecked (unverified). |
| Restore points live outside the repo: `sparsl-branch-backups/2026-11-05/sparsl.bundle`, `uncommitted.patch`, and `refs/backup/2026-11-05/*`. | `BRANCH_REPORT.md:48-65`. | Not rechecked (unverified). |
| `BRANCH_REPORT.md` is not tracked. `.gitignore:76` ignores `/BRANCH_REPORT*`, so it will not exist in a fresh clone and was never part of a `ci:local` run. | `BRANCH_REPORT.md:123`; `git check-ignore -v BRANCH_REPORT.md`. | Verified. |
| README "Known gaps" lists one gap, CUDA. | `README.md:664-670`. | This page is the wider list. |
| Benchmark logs are not checked in; every README table is historical. | `README.md:384-389`. | Open. |
| CUDA landing plan has five numbered steps and one unnumbered rule: do not flip availability before `tests/differential.rs` passes against it. | `src/backend/cuda.rs:23-44`. | Not started. |

`.devcouncil/` holds a ledger and graph for this repo but is git-ignored; it was not read (unverified for any open tasks). `BRANCH_REPORT.md:20` records a GitPulse board of 12 cards, none in progress, on 2026-11-05; the board was not queried for this page.

## 6. Doc drift noticed

| Doc | Says | Code says |
|---|---|---|
| `CHANGELOG.md:21-23` | The floor is 1.82 and stays | 1.100 (`Cargo.toml:5`) |
| `README.md:33` | Lists a "20-case mutation campaign" under Tests | A record only; no harness in the repo (section 4) |
| `README.md:664-670` | Only CUDA is a known gap | Section 1 to 5 above |
| `src/backend/mod.rs:1519-1523` against `README.md:405` | Metal overtakes rayon at about 20M non-zeros | Historical README table has Metal ahead at 1.25M, within noise |
| `README.md:635-636`, `:642-645` | Timed-out buffers stay retained until process exit; restart is the recovery boundary | `src/backend/metal.rs:524-571`: `reset_runtime` drops terminal timed-out buffers and clears quarantine |
| `src/spikes.rs:22-28`, `README.md:499` | Packed-spike SpMV is bit-identical across backends | Only on Metal's one-lane tier (`tests/spikes_backend.rs:239-245`) |
| `AGENTS.md:9`, `README.md:97` | sparsl provides gradient masks, recompute maps and `st-gate` | Not found in `src/` (see developer-guide drift table) |

## 7. How this page was produced

- Navigation was by `rg` and reading source. `devmap --root <sparsl checkout> status` on 2026-11-22 reported `is_fresh: true`, store generation 11, `degraded_reason: null`, and exported artifacts written from generation 2 (stale; `devmap build --manifest` rewrites them). No DevMap query answered a claim on this page.
- GitPulse Insights was not available in the session that produced this page, so no board or collision data was used.
- No test, build or benchmark was run. Every "Verified" statement here is a source reading or a `rg` or `git` command on 2026-11-22; none is a test result.
- Search scope for absences: `rg -uu` with `-g '!target*' -g '!.git' --max-filesize 1M`, uncapped, over the sparsl tree.
