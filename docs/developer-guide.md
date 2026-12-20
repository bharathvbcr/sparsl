# sparsl developer guide

_Read at sparsl 27f0500 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

All `path:line` citations are relative to the sparsl repository root. "(inferred)" marks a conclusion drawn from code but not stated by it. "(unverified)" marks something that was not checked.

## 1. Why sparsl exists

- **Origin.** The crate was extracted from the numeric core of a spiking-network research harness (`README.md:27`, `CHANGELOG.md:460` "Initial extraction from BINN's `binn-core`"). The code it came from had a `use_gpu: bool` that no dispatch path read, so "GPU" benchmarks timed CPU code and reported about 1.00x speedups as real (`src/lib.rs:20-26`, `src/backend/mod.rs:11-16`). Both of the crate's core properties (section 2) exist to make that failure impossible to repeat.
- **Role in the ecosystem.** sparsl is the sparse computing extension of ojas and the sparse counterpart of tessl, which is the dense Metal 4 engine (`AGENTS.md:7`, `Cargo.toml:6`). ojas's own `AGENTS.md:38` calls it optional and says no ojas manifest depends on it. No `*.toml` under ojas names sparsl (`rg -uu -l sparsl` over ojas `*.toml`, excluding `target*`, empty on 2026-11-22). sparsl's dependency graph is `rand`, `rand_chacha`, `rayon` plus the optional objc2 Metal stack, and nothing from ojas or tessl (`Cargo.toml:47-50`, `.github/workflows/ci.yml` msrv comment).
- **Scope fence.** Dense tensors, autograd, optimizers and model parameters belong in ojas. sparsl holds sparse and scan kernels only (`AGENTS.md:26`).
- **Relation to tessl.** The two share a binding stack, `objc2-metal` (`README.md:676`). They are separate crates on purpose (`README.md:678`). The two Metal sides interoperate through zero-copy `MTLBuffer` binding and `MTLSharedEvent` wait and signal; the queues are not merged: sparsl uses Metal 3 where tessl uses Metal 4 (`src/backend/metal.rs:16-20`, API at `src/backend/mod.rs:1981-2087`).

## 2. The two core properties

### 2.1 Bit-reproducibility within a backend

Same seed and same backend produce byte-identical output (`src/lib.rs:10-14`). It holds **within** a backend and not across backends (`src/lib.rs:16-18`).

- `assoc_scan` left-folds instead of reassociating, so the parallel CPU scan matches the sequential one bit for bit (`src/scan.rs:190-207`, `src/scan.rs:214-217`).
- `Backend::CpuParallel` is bit-identical to `Backend::CpuSequential`: each output element is computed by one thread in a fixed input order (`src/backend/mod.rs:61-68`). `tests/honesty.rs:111` asserts it.
- Nothing autotunes, because a runtime-chosen kernel changes the reduction order and so the floats (`src/lib.rs:12-14`).
- The one operation whose *algorithm* differs by substrate is `Device::assoc_scan`. CPU arms left-fold; Metal runs a reassociating tree (`src/backend/mod.rs:1143-1164`).

### 2.2 The honesty invariant

`Device::label()` reports the substrate that executed, not the one requested. A `Device` exists only for a backend that can run, and asking for one that cannot returns `BackendUnavailable` (`src/backend/mod.rs:3-9`, `:882-917`).

- `Device::try_new` has one availability gate for every backend, then checks that the opened substrate matches the request (`src/backend/mod.rs:882-914`). The reason for one gate is recorded at `:866-881`: a per-backend `Err` arm that could be mutated into a CPU fallback passed the whole suite on a machine where Metal works.
- `Backend::Cuda` is declared but always unavailable (`src/backend/cuda.rs:47`). See [limitations-and-known-issues.md](limitations-and-known-issues.md).
- `available_backends()` lists only backends that can run, so a benchmark driven by it cannot emit a two-arm table whose arms are the same substrate (`src/backend/mod.rs:195-202`).
- Test lock-down: `tests/honesty.rs:20` (`cuda_is_declared_but_never_available`), `:39` (`unavailable_backends_are_unconstructible`), `:63`, `:85` (`device_label_names_the_executing_substrate`).

## 3. Getting started

### 3.1 Cargo

```toml
[dependencies]
sparsl = { version = "0.3", features = ["metal"] }
```

Source: `README.md:336-339`. The crate is at version `0.3.0` (`Cargo.toml:3`).

| Feature | Default | Effect | Evidence |
|---|---|---|---|
| (none) | yes | CPU only. Builds and runs everywhere. `available_backends()` has fewer arms. | `Cargo.toml:37`, `src/lib.rs:81-83` |
| `metal` | off | Native Metal compute. The backend module is `cfg(all(target_os = "macos", feature = "metal"))`. | `Cargo.toml:40`, `src/backend/mod.rs:45` |
| `cuda` | off | Declares intent only. It does not make CUDA available. | `Cargo.toml:45`, `src/lib.rs:79` |

Without `metal`, `Backend::Metal` reports "built without the `metal` cargo feature" on macOS or "only available on macOS" elsewhere (`src/backend/mod.rs:125-132`).

MSRV is `rust-version = "1.100"` (`Cargo.toml:5`); the CI `msrv` job reads it from there (`.github/workflows/ci.yml`, job `msrv`).

### 3.2 A minimal program

Lifted from `examples/readme.rs:6-34` (the README copy at `README.md:341-371` is the same). Run it with `cargo run --release --features metal --example readme`; the example has no `required-features`, so it also runs without `metal` (`Cargo.toml:93-112` lists the `required-features` examples and `readme` is not among them).

```rust
use sparsl::{Backend, Csr, Device, LifParams};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let csr = Csr::from_adjacency(&[vec![1, 2], vec![0], vec![0, 1]]);
    let weights = vec![1.0, 2.0, 3.0, 4.0, 5.0];

    // Prefer the GPU, but never silently pretend to have one.
    let device = Device::try_new(Backend::Metal).unwrap_or_else(|why| {
        eprintln!("falling back to CPU: {why}");
        Device::cpu_parallel()
    });

    // Validates the CSR against ncols and uploads it once.
    let mut op = device.prepare(&csr, 3, &weights)?;

    let x = vec![0.5, 1.0, 1.5];
    let mut y = vec![0.0; 3];
    op.spmv(&x, &mut y)?;

    let params = LifParams::new(0.9, 0.0, 0.1)?;
    let (mut v, mut theta, mut spikes) = (vec![0.0; 3], vec![1.0; 3], vec![false; 3]);
    op.fused_spmv_lif(&x, &mut v, &mut theta, &mut spikes, params)?;

    // Connectivity is fixed; values move on the timescale of learning.
    op.set_weights(&[1.0, 2.0, 3.0, 4.0, 6.0])?;

    println!("ran on {}", op.label());
    Ok(())
}
```

Points to take from it:

- The fallback is the caller's decision, and the fallback is visible in the log. `op.label()` (`src/backend/mod.rs:1379`) tells you which substrate ran.
- **Connectivity and weights live in the operator.** Weights are uploaded at `prepare` and replaced with `set_weights` (`src/backend/mod.rs:1390`), not passed on every call. The measured reason: per-call weights forced an 80 MB host-to-device copy per dispatch on a 20M-non-zero operator (`src/backend/mod.rs:958-965`).
- `y += A · x` accumulates into `y` (`src/backend/mod.rs:1410`); clear `y` yourself if you want a plain product.
- Expected output without `metal` (`README.md:375-378`):

  ```text
  falling back to CPU: backend `Metal GPU` is unavailable: sparsl was built without the `metal` cargo feature
  ran on CPU parallel (rayon)
  ```

The crate-level doctest at `src/lib.rs:30-53` runs in CI as `cargo test --release --doc` (`.github/workflows/ci.yml`, job `test`).

## 4. Feature tour

### 4.1 CSR and CSC connectivity

| Item | Entry point |
|---|---|
| `Csr` | `src/sparse.rs:80` |
| `Csr::from_adjacency` (stable-sorts each row, keeps duplicate edges, sets `ncols = max(nrows, max_col+1)`) | `src/sparse.rs:135` (rule at `:121-127`) |
| `Csr::from_parts(row_ptr, col, ncols)` (validated) | `src/sparse.rs:99` |
| `Csr::from_parts_unchecked` (cannot reach a device kernel; `prepare` re-validates) | `src/sparse.rs:113` |
| `Csr::empty(nrows, ncols)` | `src/sparse.rs:181` |
| `Csr::to_csc`, `Csr::to_csc_rect` | `src/sparse.rs:265`, `:278` |
| `Csc`, `Csc::from_csr`, `Csc::from_csr_rect`, `Csc::incoming` | `src/sparse.rs:289`, `:336`, `:355`, `:455` |
| `CsrError` (construction failures) | `src/sparse.rs:20` |

Rules: `row_ptr` starts at 0 and is monotonic, every column index is below `ncols`, and columns within a row are non-decreasing; duplicates (multi-edges) are allowed (`src/sparse.rs:3-6`). Since 0.3.0 `Csr` stores `ncols`, and `row_ptr`/`col` are accessors, not public fields (`CHANGELOG.md:30-50`).

### 4.2 SpMV, transposed SpMV, SpMM

All run through a prepared `SparseOp` (`src/backend/mod.rs:1281`), obtained from `Device::prepare*`.

| Operation | Method | Notes |
|---|---|---|
| `y += A·x` | `SparseOp::spmv` (`:1411`) | |
| `y += Aᵀ·x` | `SparseOp::spmv_t` (`:1486`) | Needs a reverse index: build with `Device::prepare_with_transpose` (`:1099`). Otherwise `OpError::TransposeNotPrepared` (`:378`). `has_transpose` at `:1593`. |
| `Y += A·X`, `n_vec` vectors | `SparseOp::spmm` (`:1528`) | Layout is batch-minor: `x[c * n_vec + v]` (`:1509-1515`). `n_vec == 1` is bit-identical to `spmv` on the same backend (`:1525-1527`). |
| Spike-input SpMV | `SparseOp::spmv_spikes` (`:1449`) | Input is packed spikes (4.4). Bit-identical to `spmv` with the spikes expanded to 0.0/1.0 on the same backend (`:1442-1448`). Cross-backend equality is not general (section 5.1). |

The transposed product shares one weight table with the forward product, so `set_weights` updates both directions (`src/backend/mod.rs:1096-1098`).

CPU parallelism is nnz-balanced partitions, 16 per worker, so hub rows do not serialise a rayon task (`src/backend/mod.rs:2233-2246`). On Metal each operator picks one of three lane widths from its mean row length, once, in `RowKernel::for_shape` (`src/backend/metal.rs:306-318`; variants `Scalar`, `Vec8`, `Simd`).

### 4.3 LIF updates

`v <- v*decay + current`; on `v >= theta` the cell spikes, `v` resets to `v_reset` and `theta` rises by `delta_theta` (`src/backend/mod.rs:208-211`).

| Item | Entry point |
|---|---|
| `LifParams::new(decay, v_reset, delta_theta)`; rejects non-finite values with `LifParamsError::NotFinite` | `src/backend/mod.rs:243` |
| `Device::lif_integrate` (standalone, dense state) | `:1202` |
| `SparseOp::fused_spmv_lif` (SpMV then LIF without materialising the current vector) | `:1609` |
| `SparseOp::fused_spmv_spikes_lif` | `:1644` |
| Resident variants for a tick loop that uploads state once: `write_x`, `write_lif_state`, `spmv_resident`, `fused_spmv_lif_resident`, `fused_spmv_spikes_lif_resident`, `sync_y`, `sync_lif_state` | `:1685-1960` |
| `fused_spmv_spikes_lif_recurrent_steps(params, steps)`: square operators only; on Metal up to 256 ticks per command buffer | `:1889`, limit `src/backend/metal.rs:2077` |
| Pure-CPU elementwise leak/integrate, SIMD-shaped (`LANES = 8`) with a scalar oracle | `src/simd.rs:39`, `:69`, `:22` |

A membrane within an ulp of `theta` can spike on one substrate and not the other. Cross-backend comparison must treat spikes in that band as ambiguous (`src/backend/mod.rs:528-532`).

### 4.4 Spikes (bitpacked)

32 spikes per `u32`, least-significant bit first, trailing bits of the last word zero (`src/spikes.rs:30-35`).

- `SPIKES_PER_WORD` (`:38`), `packed_len` (`:42`), `pack_spikes` (`:47`), `pack_spikes_into` (`:72`), `unpack_spikes` (`:106`), `spikes_to_f32` (`:133`). These are in `sparsl::spikes`; they are not re-exported at the crate root (`src/lib.rs:117-134`).
- Exact relative to the dense path on the same backend: there is no `tolerance_for_spmv_spikes` because a 0/1 operand loses nothing (`src/spikes.rs:13-20`). The module also claims CPU and GPU agree bit for bit (`src/spikes.rs:22-28`); the test shows that holds only on the one-lane Metal tier (section 5.1).

### 4.5 Affine prefix scan

`State { a, b }` is the affine map `v' = a*v + b` (`src/scan.rs:80`). `State::combine` composes two maps and is associative, with identity `State::identity()` (`:127`, `:101`). `State` is `repr(C)`, and size and alignment are pinned by a compile-time assertion (`:71-96`), because the Metal scan uploads `&[State]` as the flat buffer `[a0, b0, a1, b1, ...]`.

| Function | Entry point |
|---|---|
| `assoc_scan(xs, combine)` (chunked, rayon, 256-element chunks) | `src/scan.rs:202`, `DEFAULT_CHUNK_SIZE` `:64` |
| `assoc_scan_chunked` (explicit chunk size) | `:218` |
| `assoc_scan_sequential` (the reference) | `:298` |
| `scan_magnitude_envelope` (input to `tolerance_for_scan`) | `:160` |
| `Device::assoc_scan` (substrate-selected) | `src/backend/mod.rs:1183` |

Spike reset is a sequential barrier. The scan parallelises only the linear sub-threshold recurrence; split on resets and scan each reset-free segment (`src/scan.rs:3-11`). The scan buys the *property* (bit-identical to sequential), not speed. The module's own measurements show no CPU crossover and a Metal loss at every size (`src/scan.rs:13-59`). See the limitations page.

### 4.6 SoA buffers

`Buffer<T>` is one contiguous typed column, one allocation per field rather than per cell (`src/buffer.rs:1-11`, `:20`). It derefs to a slice and has `from_vec`, `from_fn`, `resize`, `fill`, `get` (`:41-115`). Buffers are not a device type; they feed host-side slices to the operators (inferred from `src/buffer.rs` having no backend references).

### 4.7 Seeded RNG

`Rng` wraps `ChaCha12Rng` seeded from a `u64` (`src/rng.rs:14`, `:21`, `:30`). ChaCha is chosen for cross-platform, cross-run identical streams (`:3-6`). Methods: `next_u32`, `next_u64`, `next_f32`, `next_f64`, `gen_index`, `fill_bytes` (`:36-67`); it also implements `rand::RngCore` (`:73`). The stream is pinned by `rng_reproduces_golden_sequence` (`:120`) against `GOLDEN_SEED` (`:104`). Changing it invalidates every recorded result (`:8-10`).

### 4.8 Narrow dtypes (binary16, bfloat16)

`WeightPrecision::{F32, F16, Bf16}` selects the quantisation applied when weights become resident (`src/backend/mod.rs:589`). Entry points: `Device::prepare_f16` (`:1023`), `prepare_bf16` (`:1073`), `prepare_with` (`:1046`), and `prepare_f16_with_transpose` / `prepare_bf16_with_transpose` (`:1124`, `:1134`).

- Weights are quantised once and **accumulation stays f32** (`src/backend/mod.rs:570-577`; `src/half.rs:16-27`).
- Only plain `spmv` (and one-vector `spmm`) reads the compact 2-byte Metal buffer. `spmm`, `spmv_t`, `spmv_spikes` and `fused_spmv_lif` read a widened f32 mirror. `WeightPrecision::bytes` is not the operator's resident footprint (`src/backend/mod.rs:578-583`, `:602-604`).
- Raw bit conversions live in `sparsl::half` (line numbers in `src/half.rs`): `f32_to_f16_bits` (`:96`), `f16_bits_to_f32` (`:49`), `f32_to_bf16_bits` (`:202`), `bf16_bits_to_f32` (`:186`), slice forms (`:164`, `:217`). They are not re-exported at the root (`src/lib.rs:110-134`).
- binary16 tops out at 65504 (`HALF_MAX`, `src/half.rs:42`). Overflow becomes infinity rather than clamping to the maximum (test `overflow_becomes_infinity_rather_than_saturating`, `src/half.rs:317`). bfloat16 also overflows near the top of the f32 range: the top roughly 0.2% of positive f32 rounds to infinity (`src/half.rs:6-9`; the 3.3962e38 threshold is stated at `README.md:512`).
- Choose between the two on numerics, not speed (`README.md:448`; claim from a historical run, see limitations).

### 4.9 Transpose

See 4.2. A build for a gradient direction is `Device::prepare_with_transpose`; correctness is gated on the inner-product identity `<A·x, y> == <x, Aᵀ·y>` (`tests/transpose.rs:1-9`).

## 5. Specifications and contracts

### 5.1 Determinism scope

| Statement | Holds? | Evidence |
|---|---|---|
| Same backend, same seed, same bits | Yes | `src/lib.rs:10-14` |
| `CpuParallel` equals `CpuSequential` bitwise | Yes, asserted | `tests/honesty.rs:111` |
| Chunked CPU scan equals sequential scan bitwise | Yes | `src/scan.rs:411` (`chunked_matches_sequential_exactly`) |
| CPU equals Metal for SpMV, LIF, scan | **No**; compare with a tolerance | `src/lib.rs:16-18`, `AGENTS.md:15-25` |
| `spmv_spikes` equals `spmv` on the same spikes expanded to 0.0/1.0, on each backend | Yes | `src/backend/mod.rs:1442-1448`, `tests/spikes_backend.rs:92` |
| `spmv_spikes` equal bitwise between CPU and Metal | Only for shapes on Metal's one-lane tier (mean row length below 12); the test says the 8- and 32-lane tiers fold with a butterfly and would not match the CPU to the bit | `tests/spikes_backend.rs:239-245`, `src/backend/metal.rs:146`, `:306-318` |
| `spmm` with `n_vec == 1` equals `spmv`, same backend | Yes | `src/backend/mod.rs:1525-1527` |
| CPU reference output bits are pinned | Yes, FNV fingerprint | `tests/golden.rs:80` |

Three causes of cross-backend difference (`README.md:322-326`): reduction order, multiply-add contraction (Metal fuses `v * decay + current` into one `fma`, pinned by `tests/fma_contraction.rs:60`), and threshold proximity.

### 5.2 Cross-backend tolerance functions

Use these, never `==` or a literal epsilon (`AGENTS.md:23-25`, `src/lib.rs:87-92`). All are re-exported at the crate root (`src/lib.rs:120-123`).

| Function | For | Formula or rule | Line |
|---|---|---|---|
| `tolerance_for_elementwise(max_abs_operand)` | LIF/elementwise | `2 * f32::EPSILON * max_abs_operand` (pass the largest *operand*, not the result) | `src/backend/mod.rs:533` |
| `tolerance_for_spmv(max_row_nnz, max_abs_term, max_abs_result)` | f32 SpMV | `8 * eps * (n * term + result)` | `:563`, body `:567` |
| `tolerance_for_spmv_f16(...)` | binary16 weights vs unquantised answer | narrow formula at F16 | `:682` |
| `tolerance_for_spmv_bf16(...)` | bfloat16 weights | narrow formula at Bf16 | `:698` |
| `tolerance_for_spmv_narrow(precision, ...)` | either | `8 * n * eps(precision) * term + tolerance_for_spmv(...)`; F32 adds nothing | `:713` |
| `tolerance_for_scan(prefix_len, magnitude_envelope)` | CPU vs Metal scan | `8 * eps * prefix_len * max(envelope, 1)`; non-finite envelope returns non-finite | `:762` |

Pass the longest row (`max_row_nnz`) and the longest prefix compared, not the mean (`src/backend/mod.rs:557-558`, `:752`). Derive the scan envelope with `scan_magnitude_envelope`. A CPU and a GPU operator built by `prepare_f16` hold the *same* quantised values, so a CPU-versus-GPU comparison of them is bounded by plain `tolerance_for_spmv`; the f16 bound answers "how far from the unquantised weights" (`:999-1007`). The bounds are tested from above as well as below (`src/backend/mod.rs:2668`).

### 5.3 Validation and errors

| Error | When | Entry |
|---|---|---|
| `BackendUnavailable { requested, reason }` | `Device::try_new` for a backend that cannot run | `src/backend/mod.rs:142` |
| `SparsePlanError` | `Device::prepare*`: `EmptyRowPtr`, `NonZeroStart`, `NotMonotonic`, `NnzMismatch`, `ColumnOutOfRange`, `RowUnsorted`, `NcolsMismatch`, `TooLarge`, `WeightsLen`, `Allocation`, `Backend` | `:277-305` |
| `OpError` | per call: `Length`, `TooShort`, `SizeOverflow`, `TransposeNotPrepared`, `Backend`, `Execution` | `:357-392` |
| `LifParamsError` | non-finite LIF parameter | `:221` |
| `CsrError` | `Csr`/`Csc` construction | `src/sparse.rs:20` |
| `MetalResetError`, `Device::reset_metal` | clearing Metal quarantine | `:163`, `:833` |

`validate_csr` re-validates structure, row order and `csr.ncols() == ncols` on every `prepare`, because `from_parts_unchecked` exists (`src/backend/mod.rs:2110-2116`, called at `:1313`). `OpError::Backend` (device declined) and `OpError::Execution` (submitted, then failed or timed out) are distinct on purpose (`:350-355`, `:383-387`).

Metal completion is bounded: a command buffer that is not terminal after `METAL_COMMAND_TIMEOUT` (60 s, `src/backend/metal.rs:355`) quarantines the process-wide Metal backend, and `Backend::unavailable_reason` then reports it. Restarting the process is the documented recovery, although `Device::reset_metal` can clear it when no permits are outstanding and all timed-out buffers are terminal (`src/backend/mod.rs:825-831`, `README.md:642-645`).

### 5.4 Unsafe surface

The crate does **not** set `#![forbid(unsafe_code)]` (`AGENTS.md:27-31`). `rg -n unsafe src` on 2026-11-22 matches the sites in `AGENTS.md:41-57`:

1. CPU kernels write disjoint output indices from rayon workers via a raw address: `src/backend/mod.rs:2300`, `:2392`, `:2436`, `:2455`, `:2538-2540`. Soundness rests on `parallel_line_partitions` (`:2237`) returning disjoint ranges. Changing it is a memory-safety change.
2. `unsafe impl Send/Sync` for `RetainedCommandBuffer`, `MetalDevice`, `MetalSparse`: `src/backend/metal.rs:125-126`, `:685-686`, `:701-702`.
3. objc2/Metal FFI calls: `src/backend/metal.rs:1033`, `:1405`, `:1427`, `:3263`, `:3286`, `:3321`, `:3350`, `:3385`, `:3429`, `:3458`.

A fourth surface needs a SAFETY comment (`AGENTS.md:32-33`). `src/simd.rs:5` claims "No `unsafe`" and `rg` finds none in that file.

The GPU kernels index `x[col[i]]` with no range check. That is sound only because `SparseOp::prepare` validated every index and `SparseOp` is the only route to a kernel (`src/backend/mod.rs:18-25`). Hence `backend::metal` is `pub(crate)` (section 7).

### 5.5 MSRV and toolchain

`rust-version = "1.100"` (`Cargo.toml:5`), raised from 1.82 on 2026-11-12 (`CHANGELOG.md:11`). `f16` is still unstable on 1.100 (E0658), so binary16 stays raw `u16` bits (`src/half.rs:11-14`, `CHANGELOG.md:15-17`). `.cargo/config.toml` sets a 3-day dependency cooldown (`.cargo/config.toml:4`). `proptest` is pinned to `=1.6.0` and lifting the pin is left as a separate decision (`Cargo.toml:86-91`).

## 6. Testing

Commands that exist: `scripts/ci_local.sh` mirrors the CI gates (fmt, clippy, release tests, doctests, then the Metal pass with `MTL_SHADER_VALIDATION=1` and `--test-threads=1`, the `readme` example, and the release-ready gate when the tree is clean; `scripts/ci_local.sh:8-36`). Day to day:

```sh
cargo test                      # AGENTS.md:75-76
cargo test --features metal     # AGENTS.md:78-79
MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  cargo test --features metal --release --all-targets -- --test-threads=1   # CI form, ci.yml job "metal"
PROPTEST_CASES=5000 cargo test --release --features metal --test differential   # README.md:604-605
```

| Suite | What it pins | Evidence |
|---|---|---|
| `tests/differential.rs` | Every available backend against the sequential CPU reference; boundary shapes 31/32/33 and 255/256/257; zero-row, zero-edge, single-row. Starts with a canary that fails if a `metal` build on macOS finds no Metal. | header `:1-5`, canary `:19-40`, default 48 cases `:272`, cap `:273`; the shape table is `SHAPES` at `tests/common/mod.rs:244`, and the 0/1/31/32/33/255/256/257/4096 sizes are `:214` (`lif_integrate_matches_reference`); README description at `README.md:602` |
| `tests/honesty.rs` | Honesty invariant and CPU parallel equals sequential | `:20-111` |
| `tests/golden.rs` | FNV fingerprint of the CPU reference's output bits | `:80` |
| `tests/fma_contraction.rs` | Every non-spiking GPU membrane matches one of two roundings bitwise | `:60` |
| `tests/stress.rs` | Malformed CSR, out-of-range columns never reach a device, concurrency, soak | header `:1-14` |
| `tests/scan_backend.rs`, `spmm.rs`, `transpose.rs`, `spikes_backend.rs`, `narrow_backend.rs` | per-feature backends contracts | file headers |
| `tests/comparison_guards.rs` | The shared comparator itself (length, tolerance, NaN, infinity) | header `:1` |
| `tests/wave3_usefulness.rs` | Resident-step API and hub-row bit-identity | `:9`, `:45` |
| `tests/differential.proptest-regressions` | Saved failing seeds, replayed first | file header |

Scheduled soak: 50,000 randomized operations plus 12 repeats of the full suite, on macOS, nightly at 05:10 UTC (`.github/workflows/ci.yml`, job `soak`). Hosted `macos-26` runners expose Metal, so the Metal job runs the real suite; a missing device fails loudly (`ci.yml` comment on job `metal`).

**Mutation campaign.** The README says 20 defects were injected and four survived, each closing a real gap (`README.md:649-660`). The surviving-mutant fixes are visible in the code: sentinel tails on kernel-written buffers (`src/backend/metal.rs:321-330`), the golden suite, the single `try_new` gate, and two-sided tolerance asserts. **No mutation harness or configuration is in the repository.** An uncapped `rg -uu -l -i 'mutant|mutation'` (excluding `target*` and `.git`) on 2026-11-22 matched only prose (README, CHANGELOG, source and test comments, `ci.yml:31`), `build.rs`, one proptest seed file and `.devcouncil/graph/code_graph.json`. The campaign is a recorded result, not something to re-run from this checkout (inferred from absence).

## 7. For AI coding agents

Invariants from `AGENTS.md` that a change must keep:

1. **Honesty.** `Device::label()` names what executed. No silent fallback. Unavailable returns `BackendUnavailable` with a reason (`AGENTS.md:13`).
2. **Fail-closed validation.** Every path to a kernel validates connectivity. `Device::prepare` is the gate (`AGENTS.md:14`).
3. **Bit-identical within a backend, tolerance across** (`AGENTS.md:15-25`). Do not write a test that compares Metal to CPU with `==`. Use the matching `tolerance_for_*`.
4. **No dense-framework duplication** (`AGENTS.md:26`).
5. **Unsafe is confined to three surfaces** (`AGENTS.md:27-57`; section 5.4).

Pitfalls:

- **`backend::metal` is `pub(crate)` on purpose** (`src/backend/mod.rs:33-46`). `MetalDevice::prepare` trusts its `SparseShape`, and the kernels index `x[col[i]]` unchecked. An audit reached an out-of-bounds device read from safe caller code while the module was public. Do not re-export it. Metal-only unit tests therefore live inside `src/backend/metal.rs` (`tests/wave3_usefulness.rs:3-4`).
- **Do not add an autotuner or a runtime-chosen kernel.** It changes reduction order and breaks within-backend reproducibility (`src/lib.rs:12-14`).
- **Do not change the summation or iteration order, the RNG or the LIF update casually.** `tests/golden.rs` will move, which means every downstream replay hash is invalid (`tests/golden.rs:14-17`).
- **Do not widen a tolerance until a test passes.** A mutation that widened one to `f32::MAX` once survived; the tests assert an upper bound (`src/lib.rs:87-92`, `src/backend/mod.rs:2668`).
- **Pass the largest operand, not the result,** to `tolerance_for_elementwise`; the older signature under-bounded by about 37 orders of magnitude under cancellation (`src/backend/mod.rs:513-526`).
- **Edit `src/kernels/spmv.metal` and make sure it rebuilds.** `build.rs` declares it a build input because `include_str!` alone once left a stale kernel while tests passed (`build.rs:10-13`, `src/lib.rs:105-108`).
- **A passing CPU-only run is not Metal coverage.** The differential suite iterates `available_backends()`, so without `--features metal` there is no GPU arm. The canary exists because of that (`tests/differential.rs:19-25`).
- **CUDA flag.** `cuda` changes nothing at runtime. Do not flip `Backend::Cuda` availability before `tests/differential.rs` passes against it (`src/backend/cuda.rs:41-44`).
- **Re-measure before citing a benchmark.** The README's tables are retained historical numbers with no checked-in logs (`README.md:384-389`). The examples are the source of truth and print provenance (`examples/support/mod.rs`).
- **Pins and versions.** Changing the version means keeping README Status, CHANGELOG top entry, its footer link and `Cargo.lock` in step. `scripts/check_release_ready.sh` enforces it, along with a clean tree (`:17-68`).

Where to look first (navigation for this page was by `rg` and reading; see the DevMap note in the limitations page, section 7):

| Question | Start at |
|---|---|
| How is a backend chosen and labelled? | `src/backend/mod.rs:882` |
| How is a CSR validated for devices? | `src/backend/mod.rs:2116` |
| How does the CPU parallel path partition work? | `src/backend/mod.rs:2195-2246` |
| What does the Metal path do per call? | `src/backend/metal.rs:2145` (spmv), `:2383` (spmm) |
| Why does `Backend::Cuda` exist? | `src/backend/cuda.rs` |

## 8. Doc drift noticed

| Doc | Says | Code says |
|---|---|---|
| `CHANGELOG.md:21-23` ([Unreleased], second bullet) | "`rust-version = "1.82"` is correct and stays" | `Cargo.toml:5` is `1.100`; the first bullet (`CHANGELOG.md:11`) supersedes it. The second bullet is stale history. |
| `Cargo.toml:86-91` | Cargo 1.82 constraints on the proptest pin | Stated as no longer applying in the same comment; only the pin remains. Not an error, but easy to misread. |
| `src/backend/cuda.rs:41` | "Step 6 is the one that matters" | The list above it has five numbered steps (`:27-39`); the differential-suite point is not a numbered step. |
| `README.md:101-103` (resolved), ojas `docs/architecture.md:31` | Crossover benchmarks characterise where sparse formats beat dense GEMM | Resolved in `sparsl`: `README.md:103` now distinguishes backend-crossover suites (`crossover`, `batch_crossover`, `scan_crossover`, `spike_crossover`, `narrow_crossover`) from `examples/dense_crossover.rs`, which benchmarks `sparsl` CSR SpMV/SpMM against Apple Accelerate `cblas_sgemv`/`cblas_sgemm` under `--features accelerate` on macOS (failing closed elsewhere). The README's examples list is generated and checked by `scripts/sync_docs.py` against `examples/*.rs`. |
| tessl `README.md:670` | sparsl is "Metal 4 sparse matrix multiplication" | `src/backend/metal.rs:19-20` says sparsl uses Metal 3 and tessl Metal 4; `rg -i "MTL4\|metal 4"` over sparsl `src/` and `Cargo.toml` hits only comments. |
| `AGENTS.md:9`, `README.md:97` (resolved) | Previously claimed sparse gradient masking, dynamic sparse recompute maps and event gating (`st-gate`) | Resolved: removed from `sparsl/README.md` and `sparsl/AGENTS.md` and guarded by `scripts/sync_docs.py --check`. |
| `src/spikes.rs:22-28`, `README.md:499` | Packed-spike SpMV is bit-identical across backends | `tests/spikes_backend.rs:239-245`: only on the one-lane Metal tier. |
| `README.md:635-636`, `:642-645` | Timed-out buffers stay retained until process exit; restarting the process is the recovery boundary | `src/backend/metal.rs:524-571` (`reset_runtime`) drops terminal timed-out buffers and clears quarantine; `Device::reset_metal` exposes it. |
| `README.md:33` | Lists a "20-case mutation campaign" under Tests | No harness in the repo (section 6); a record only. |
| `README.md:664-670` | "Known gaps" lists only CUDA | See [limitations-and-known-issues.md](limitations-and-known-issues.md) for gaps recorded elsewhere. |
