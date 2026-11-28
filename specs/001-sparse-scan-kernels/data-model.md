# Data Model

sparsl has no database, wire format or serialization. Its data model is the in-memory type set below; every name is a public item re-exported from `src/lib.rs` unless marked otherwise. Persistence is none.

## 1. Entities & Types

| Entity | Defined in | Role |
| :--- | :--- | :--- |
| `Backend` | `src/backend/mod.rs` | Enum naming a substrate: `CpuSequential`, `CpuParallel`, `Metal`, `Cuda`. `Cuda` is declared and never available. |
| `BackendUnavailable` | `src/backend/mod.rs` | Error value from `Device::try_new`: the requested backend and the reason. |
| `Device` | `src/backend/mod.rs` | A handle that exists only for a backend that can execute. `label()` names the substrate that opened. Prepares operators and runs `lif_integrate` and `assoc_scan`. |
| `SparseOp` | `src/backend/mod.rs` | A prepared operator: validated connectivity plus resident weights. The only route to a sparse kernel. Methods include `spmv`, `spmv_t`, `spmm`, `spmv_spikes`, `fused_spmv_lif`, `fused_spmv_spikes_lif`, the resident variants and `set_weights`. |
| `SparseShape` | `src/backend/mod.rs` | The validated shape a backend trusts. Its Metal consumer is `pub(crate)` on purpose. |
| `WeightPrecision` | `src/backend/mod.rs` | `F32`, `F16`, `Bf16`: the quantisation applied when weights become resident. Accumulation stays f32. |
| `LifParams` | `src/backend/mod.rs` | `decay`, `v_reset`, `delta_theta`; `LifParams::new` rejects non-finite values with `LifParamsError`. |
| `Csr` | `src/sparse.rs` | Compressed sparse row connectivity: `row_ptr`, `col`, stored `ncols`; accessors, not public fields, since 0.3.0. |
| `Csc` | `src/sparse.rs` | Reverse index over a `Csr`; each entry names its CSR row and its slot in the forward weight table, so one value table serves both directions. |
| `State` | `src/scan.rs` | The affine map `v' = a*v + b`; `repr(C)`, size and alignment pinned by a compile-time assertion. `combine` is associative with `State::identity()`. |
| `Buffer<T>` | `src/buffer.rs` | One contiguous typed column; one allocation per field. |
| `Rng` | `src/rng.rs` | `ChaCha12Rng` seeded from a `u64`; stream pinned by a unit test. |
| `Tick` | `src/time.rs` | Tick type. |
| spike words | `src/spikes.rs` (module path `sparsl::spikes`, not re-exported at the crate root) | 32 spikes per `u32`, least-significant bit first, trailing bits of the last word zero. |
| `half` conversions | `src/half.rs` (module path `sparsl::half`) | binary16 and bfloat16 as raw `u16` bits, because `f16` is unstable on rustc 1.100. |

### Errors

| Error | Raised when |
| :--- | :--- |
| `BackendUnavailable { requested, reason }` | `Device::try_new` for a backend that cannot run. |
| `SparsePlanError` | `Device::prepare*`: `EmptyRowPtr`, `NonZeroStart`, `NotMonotonic`, `NnzMismatch`, `ColumnOutOfRange`, `RowUnsorted`, `NcolsMismatch`, `TooLarge`, `WeightsLen`, `Allocation`, `Backend`. |
| `OpError` | Per call: `Length`, `TooShort`, `SizeOverflow`, `TransposeNotPrepared`, `Backend` (device declined), `Execution` (submitted, then failed or timed out). |
| `LifParamsError` | A non-finite LIF parameter. |
| `CsrError` | `Csr` and `Csc` construction. |
| `MetalResetError` | `Device::reset_metal` refusing to clear quarantine. |

## 2. Invariants

1. A `Device` exists only for a backend that can execute; its label is the substrate that ran (`Device::try_new`).
2. A `SparseOp` exists only for connectivity validated against its column count: `row_ptr[0] == 0`, `row_ptr` monotonic, `row_ptr.last() == col.len()`, every column below `ncols`, columns non-decreasing within a row (duplicates allowed), `csr.ncols() == ncols`, and every dimension fits `u32`. `validate_csr` re-checks on every `prepare` because `Csr::from_parts_unchecked` exists.
3. Same backend and seed give identical bits. `CpuParallel` equals `CpuSequential` bitwise. The CPU scan equals the sequential left fold bitwise. The Metal scan reassociates and is held to `tolerance_for_scan`.
4. `spmm` with `n_vec == 1` and `spmv_spikes` over expanded spikes equal `spmv` bitwise on the same backend.
5. One weight table serves the forward and transposed products, so `set_weights` updates both.
6. A non-terminal Metal command buffer after the deadline quarantines Metal process-wide and its buffers stay retained; shared scratch is never handed back while stalled GPU work may touch it.
7. `unsafe` is confined to three surfaces: CPU parallel output writes (disjointness proved by `parallel_line_partitions`), `Send`/`Sync` assertions over Metal objects, and objc2 FFI calls.
