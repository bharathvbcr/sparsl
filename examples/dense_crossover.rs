//! Sparse CSR SpMV & SpMM versus dense GEMV/GEMM and Apple Accelerate baselines.
//!
//! Benchmarks `sparsl` CSR SpMV (batch = 1) and SpMM (batch = 8, 32) across
//! matrix dimensions and densities against:
//! - Portable dense CPU GEMV/GEMM (`Dense CPU (ref)`), always available.
//! - On macOS with `--features accelerate`:
//!   - Apple Accelerate CBLAS dense `cblas_sgemv` / `cblas_sgemm`
//!   - Apple Accelerate Sparse BLAS (`sparse_matrix_vector_product_dense_float`
//!     / `sparse_matrix_product_dense_float`)
//! - On macOS with `--features metal`: `sparsl`'s `Metal GPU` backend alongside
//!   `CPU sequential` and `CPU parallel (rayon)`.
//!
//! Every arm is verified against an independent scalar oracle before timing
//! begins. Warmup and sampling use paired, order-balanced rounds, and any row
//! whose arm or ratio max/min spread exceeds `SPARSL_BENCH_MAX_SPREAD`
//! (default `1.20`) is flagged `NOISY`.
//!
//! Environment overrides (all bounded):
//! - `SPARSL_BENCH_WARMUP_ROUNDS` (0..=16, default 4)
//! - `SPARSL_BENCH_ROUNDS` (even 4..=32, default 8)
//! - `SPARSL_BENCH_ITERS` (1..=100, default 5)
//! - `SPARSL_BENCH_MAX_SPREAD` (1.01..=10.0, default 1.20)
//! - `SPARSL_BENCH_DENSE_SIZES` (comma-separated sizes in 16..=8192)
//!
//! Run on Linux / CPU-only:
//! `cargo run --release --example dense_crossover`
//!
//! Run on Apple Silicon with Metal and Apple Accelerate vendor baselines:
//! `cargo run --release --features metal,accelerate --example dense_crossover`

mod support;

use std::env;
use std::time::Instant;

use sparsl::{available_backends, tolerance_for_spmv, Backend, Csr, Device, Rng, SparseOp};
use support::{
    balanced_arm_order, env_max_spread, exceeds_noise_bound, max_abs_finite, max_abs_product,
    max_row_nnz, milliseconds_per_iteration, paired_ratio_stats, reference_spmv,
    verify_float_output, BenchConfig, SampleStats,
};

const DEFAULT_SIZES: &[usize] = &[512, 1_024, 2_048, 4_096];
const MIN_SIZE: usize = 16;
const MAX_SIZE: usize = 8_192;
const DENSITIES: &[f32] = &[0.005, 0.02, 0.05, 0.20];
const BATCHES: &[usize] = &[1, 8, 32];
const SEED_BASE: u64 = 0xDE45_E001;
const DEFAULT_ITERS: usize = 5;
const MAX_ITERS: usize = 100;
const DEFAULT_MAX_SPREAD: f64 = 1.20;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn coprime_stride(n: usize) -> usize {
    let mut s = 3usize;
    while s < n {
        if gcd(s, n) == 1 {
            return s;
        }
        s += 2;
    }
    1
}

/// Build a deterministic CSR matrix and its exact row-major dense equivalent.
///
/// Every row uses a stride coprime to `n` so column indices within a row are
/// strictly unique and `dense[r * n + c]` matches the CSR entry without
/// collisions.
fn build_sparse_and_dense(n: usize, density: f32, seed: u64) -> (Csr, Vec<f32>, Vec<f32>) {
    let nnz_per_row = (((n as f32) * density).round() as usize).clamp(1, n);
    let stride = coprime_stride(n);
    let mut rng = Rng::new(seed);
    let mut adj: Vec<Vec<u32>> = vec![Vec::with_capacity(nnz_per_row); n];
    for (r, row) in adj.iter_mut().enumerate() {
        for i in 0..nnz_per_row {
            row.push(((r + i * stride) % n) as u32);
        }
    }
    let csr = Csr::from_adjacency(&adj);
    let weights: Vec<f32> = (0..csr.nnz()).map(|_| rng.next_f32() - 0.5).collect();

    let mut dense = vec![0.0f32; n * n];
    for row in 0..n {
        let start = csr.row_ptr()[row] as usize;
        let end = csr.row_ptr()[row + 1] as usize;
        for (&weight, &col) in weights[start..end].iter().zip(&csr.col()[start..end]) {
            dense[row * n + col as usize] = weight;
        }
    }
    (csr, weights, dense)
}

/// Independent scalar `Y += A * X` oracle in batch-minor layout (`x[c * n_vec + v]`).
fn reference_spmm(
    csr: &Csr,
    weights: &[f32],
    x: &[f32],
    n_vec: usize,
    initial: &[f32],
) -> Result<Vec<f32>, String> {
    let nrows = csr.nrows();
    if initial.len() != nrows * n_vec {
        return Err(format!(
            "initial output length {} differs from nrows * n_vec ({})",
            initial.len(),
            nrows * n_vec
        ));
    }
    let mut out = initial.to_vec();
    for row in 0..nrows {
        let start = csr.row_ptr()[row] as usize;
        let end = csr.row_ptr()[row + 1] as usize;
        for v in 0..n_vec {
            let mut sum = 0.0f32;
            for (&weight, &col) in weights[start..end].iter().zip(&csr.col()[start..end]) {
                sum += weight * x[col as usize * n_vec + v];
            }
            out[row * n_vec + v] += sum;
        }
    }
    Ok(out)
}

/// Portable dense row-major `y += A * x` reference.
fn dense_cpu_gemv(dense: &[f32], n: usize, x: &[f32], y: &mut [f32]) {
    for (row, dst) in y.iter_mut().enumerate().take(n) {
        let row_slice = &dense[row * n..(row + 1) * n];
        let mut sum = 0.0f32;
        for (&a, &xv) in row_slice.iter().zip(x) {
            sum += a * xv;
        }
        *dst += sum;
    }
}

/// Portable dense row-major `Y += A * X` reference (`X` and `Y` batch-minor).
fn dense_cpu_gemm(dense: &[f32], n: usize, n_vec: usize, x: &[f32], y: &mut [f32]) {
    for row in 0..n {
        let row_slice = &dense[row * n..(row + 1) * n];
        let y_row = &mut y[row * n_vec..(row + 1) * n_vec];
        for (col, &a) in row_slice.iter().enumerate() {
            let x_row = &x[col * n_vec..(col + 1) * n_vec];
            for (dst, &xv) in y_row.iter_mut().zip(x_row) {
                *dst += a * xv;
            }
        }
    }
}

fn parse_sizes_from_env() -> Result<Vec<usize>, String> {
    match env::var("SPARSL_BENCH_DENSE_SIZES") {
        Err(env::VarError::NotPresent) => Ok(DEFAULT_SIZES.to_vec()),
        Err(env::VarError::NotUnicode(_)) => {
            Err("SPARSL_BENCH_DENSE_SIZES is not valid Unicode".to_owned())
        }
        Ok(raw) => parse_size_list(&raw),
    }
}

fn parse_size_list(raw: &str) -> Result<Vec<usize>, String> {
    let mut sizes = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let n = trimmed
            .parse::<usize>()
            .map_err(|_| format!("SPARSL_BENCH_DENSE_SIZES entry {trimmed:?} is not an integer"))?;
        if !(MIN_SIZE..=MAX_SIZE).contains(&n) {
            return Err(format!(
                "SPARSL_BENCH_DENSE_SIZES entry {n} must be in {MIN_SIZE}..={MAX_SIZE}"
            ));
        }
        sizes.push(n);
    }
    if sizes.is_empty() {
        return Err("SPARSL_BENCH_DENSE_SIZES must list at least one size".to_owned());
    }
    Ok(sizes)
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
mod accelerate {
    use std::ffi::{c_int, c_void};

    use sparsl::Csr;

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const SPARSE_SUCCESS: c_int = 0;

    type SparseMatrixFloat = *mut c_void;

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemv(
            order: c_int,
            trans_a: c_int,
            m: c_int,
            n: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            x: *const f32,
            inc_x: c_int,
            beta: f32,
            y: *mut f32,
            inc_y: c_int,
        );

        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );

        fn sparse_matrix_create_float(m: u64, n: u64) -> SparseMatrixFloat;
        fn sparse_insert_row_float(
            a: SparseMatrixFloat,
            row: i64,
            nz: u64,
            val: *const f32,
            indx: *const i64,
        ) -> c_int;
        fn sparse_commit(a: SparseMatrixFloat) -> c_int;
        fn sparse_matrix_vector_product_dense_float(
            op_a: c_int,
            alpha: f32,
            a: SparseMatrixFloat,
            x: *const f32,
            inc_x: i64,
            y: *mut f32,
            inc_y: i64,
        ) -> c_int;
        fn sparse_matrix_product_dense_float(
            order: c_int,
            op_a: c_int,
            n: u64,
            alpha: f32,
            a: SparseMatrixFloat,
            b: *const f32,
            ldb: i64,
            c: *mut f32,
            ldc: i64,
        ) -> c_int;
        fn sparse_matrix_destroy(a: SparseMatrixFloat) -> c_int;
    }

    pub fn sgemv(dense: &[f32], n: usize, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        let dim = c_int::try_from(n).map_err(|_| format!("dimension {n} overflows c_int"))?;
        assert!(dense.len() >= n * n);
        assert!(x.len() >= n);
        assert!(y.len() >= n);
        // SAFETY: `dense` holds at least `n * n` elements, `x` and `y` hold at
        // least `n` elements, and `y` does not alias `dense` or `x`. Safe Rust
        // cannot invoke Apple Accelerate's CBLAS C ABI directly.
        unsafe {
            cblas_sgemv(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                dim,
                dim,
                1.0,
                dense.as_ptr(),
                dim,
                x.as_ptr(),
                1,
                1.0,
                y.as_mut_ptr(),
                1,
            );
        }
        Ok(())
    }

    pub fn sgemm(
        dense: &[f32],
        n: usize,
        n_vec: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        let dim = c_int::try_from(n).map_err(|_| format!("dimension {n} overflows c_int"))?;
        let batch = c_int::try_from(n_vec).map_err(|_| format!("batch {n_vec} overflows c_int"))?;
        assert!(dense.len() >= n * n);
        assert!(x.len() >= n * n_vec);
        assert!(y.len() >= n * n_vec);
        // SAFETY: `dense` is `n x n` row-major, `x` and `y` are `n x n_vec`
        // row-major (matching sparsl's batch-minor layout), and `y` does not
        // alias `dense` or `x`. Safe Rust cannot invoke CBLAS directly.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                dim,
                batch,
                dim,
                1.0,
                dense.as_ptr(),
                dim,
                x.as_ptr(),
                batch,
                1.0,
                y.as_mut_ptr(),
                batch,
            );
        }
        Ok(())
    }

    pub struct AccelerateSparse {
        handle: SparseMatrixFloat,
        n: usize,
    }

    impl AccelerateSparse {
        pub fn from_csr(csr: &Csr, weights: &[f32], ncols: usize) -> Result<Self, String> {
            let nrows = csr.nrows();
            // SAFETY: Allocates an opaque Accelerate sparse matrix handle; null
            // is checked immediately below. Safe Rust cannot call Accelerate
            // Sparse BLAS C functions directly.
            let handle = unsafe { sparse_matrix_create_float(nrows as u64, ncols as u64) };
            if handle.is_null() {
                return Err("sparse_matrix_create_float returned null".to_owned());
            }
            let matrix = Self { handle, n: nrows };
            let mut col_buf: Vec<i64> = Vec::new();
            for row in 0..nrows {
                let start = csr.row_ptr()[row] as usize;
                let end = csr.row_ptr()[row + 1] as usize;
                let row_cols = &csr.col()[start..end];
                let row_vals = &weights[start..end];
                col_buf.clear();
                col_buf.extend(row_cols.iter().map(|&c| i64::from(c)));
                // SAFETY: `matrix.handle` is valid and non-null; `row_vals` and
                // `col_buf` both have length `row_cols.len()`.
                let status = unsafe {
                    sparse_insert_row_float(
                        matrix.handle,
                        row as i64,
                        row_cols.len() as u64,
                        row_vals.as_ptr(),
                        col_buf.as_ptr(),
                    )
                };
                if status != SPARSE_SUCCESS {
                    return Err(format!(
                        "sparse_insert_row_float failed at row {row} with status {status}"
                    ));
                }
            }
            // SAFETY: `matrix.handle` is valid and all rows have been inserted.
            let status = unsafe { sparse_commit(matrix.handle) };
            if status != SPARSE_SUCCESS {
                return Err(format!("sparse_commit failed with status {status}"));
            }
            Ok(matrix)
        }

        pub fn spmv(&self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
            assert!(x.len() >= self.n);
            assert!(y.len() >= self.n);
            // SAFETY: `self.handle` is committed and valid; `x` and `y` have at
            // least `self.n` elements and do not alias.
            let status = unsafe {
                sparse_matrix_vector_product_dense_float(
                    CBLAS_NO_TRANS,
                    1.0,
                    self.handle,
                    x.as_ptr(),
                    1,
                    y.as_mut_ptr(),
                    1,
                )
            };
            if status != SPARSE_SUCCESS {
                return Err(format!(
                    "sparse_matrix_vector_product_dense_float failed with status {status}"
                ));
            }
            Ok(())
        }

        pub fn spmm(&self, x: &[f32], n_vec: usize, y: &mut [f32]) -> Result<(), String> {
            assert!(x.len() >= self.n * n_vec);
            assert!(y.len() >= self.n * n_vec);
            // SAFETY: `self.handle` is committed and valid; `x` and `y` are
            // `n x n_vec` row-major buffers that do not alias.
            let status = unsafe {
                sparse_matrix_product_dense_float(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    n_vec as u64,
                    1.0,
                    self.handle,
                    x.as_ptr(),
                    n_vec as i64,
                    y.as_mut_ptr(),
                    n_vec as i64,
                )
            };
            if status != SPARSE_SUCCESS {
                return Err(format!(
                    "sparse_matrix_product_dense_float failed with status {status}"
                ));
            }
            Ok(())
        }
    }

    impl Drop for AccelerateSparse {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was created by
                // `sparse_matrix_create_float` and is destroyed exactly once.
                unsafe {
                    sparse_matrix_destroy(self.handle);
                }
            }
        }
    }
}

enum ArmKind {
    Sparsl {
        backend: Backend,
        op: Box<SparseOp>,
    },
    DenseCpuRef,
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    AccelerateDense,
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    AccelerateSparse(accelerate::AccelerateSparse),
}

struct Arm {
    label: String,
    kind: ArmKind,
    is_primary_dense_baseline: bool,
    output: Vec<f32>,
}

impl Arm {
    fn run_once(&mut self, dense: &[f32], n: usize, x: &[f32], n_vec: usize) -> Result<(), String> {
        let out = &mut self.output;
        match &self.kind {
            ArmKind::Sparsl { op, .. } => {
                if n_vec == 1 {
                    op.spmv(x, out)
                        .map_err(|error| format!("{} spmv failed: {error}", op.label()))
                } else {
                    op.spmm(x, n_vec, out)
                        .map_err(|error| format!("{} spmm failed: {error}", op.label()))
                }
            }
            ArmKind::DenseCpuRef => {
                if n_vec == 1 {
                    dense_cpu_gemv(dense, n, x, out);
                } else {
                    dense_cpu_gemm(dense, n, n_vec, x, out);
                }
                Ok(())
            }
            #[cfg(all(target_os = "macos", feature = "accelerate"))]
            ArmKind::AccelerateDense => {
                if n_vec == 1 {
                    accelerate::sgemv(dense, n, x, out)
                } else {
                    accelerate::sgemm(dense, n, n_vec, x, out)
                }
            }
            #[cfg(all(target_os = "macos", feature = "accelerate"))]
            ArmKind::AccelerateSparse(sparse) => {
                if n_vec == 1 {
                    sparse.spmv(x, out)
                } else {
                    sparse.spmm(x, n_vec, out)
                }
            }
        }
    }

    fn tolerance(&self, n: usize, row_nnz: usize, term_scale: f32, ref_scale: f32) -> f32 {
        match &self.kind {
            ArmKind::Sparsl { backend, .. } => {
                if backend.is_gpu() {
                    tolerance_for_spmv(row_nnz, term_scale, ref_scale)
                } else {
                    0.0
                }
            }
            ArmKind::DenseCpuRef => tolerance_for_spmv(n, term_scale, ref_scale),
            #[cfg(all(target_os = "macos", feature = "accelerate"))]
            ArmKind::AccelerateDense => tolerance_for_spmv(n, term_scale, ref_scale),
            #[cfg(all(target_os = "macos", feature = "accelerate"))]
            ArmKind::AccelerateSparse(_) => tolerance_for_spmv(row_nnz, term_scale, ref_scale),
        }
    }
}

fn time_arm(
    arm: &mut Arm,
    dense: &[f32],
    n: usize,
    x: &[f32],
    n_vec: usize,
    iterations: usize,
) -> Result<f64, String> {
    let start = Instant::now();
    for _ in 0..iterations {
        arm.output.fill(0.0);
        arm.run_once(dense, n, x, n_vec)?;
    }
    let elapsed = start.elapsed();
    std::hint::black_box(&arm.output);
    Ok(milliseconds_per_iteration(elapsed, iterations))
}

fn main() {
    let config = BenchConfig::from_env(DEFAULT_ITERS, MAX_ITERS).unwrap_or_else(|error| {
        eprintln!("dense_crossover configuration error: {error}");
        std::process::exit(2);
    });
    let sizes = parse_sizes_from_env().unwrap_or_else(|error| {
        eprintln!("dense_crossover configuration error: {error}");
        std::process::exit(2);
    });
    let max_spread = env_max_spread(DEFAULT_MAX_SPREAD).unwrap_or_else(|error| {
        eprintln!("dense_crossover configuration error: {error}");
        std::process::exit(2);
    });

    let backends = available_backends();
    let devices: Vec<(Backend, Device)> = backends
        .iter()
        .copied()
        .map(|backend| {
            let device = Device::try_new(backend).unwrap_or_else(|error| {
                panic!(
                    "advertised backend {} failed to open: {error}",
                    backend.label()
                )
            });
            (backend, device)
        })
        .collect();

    support::print_provenance("dense_crossover", config);
    println!(
        "  workload: sizes={sizes:?}, densities={DENSITIES:?}, batches={BATCHES:?}, seed=0x{SEED_BASE:X}^(n,density_idx)"
    );
    println!("  noise_bound: max_spread={max_spread:.2} (rows above this are flagged NOISY)");
    println!(
        "  sparsl_backends: {}",
        devices
            .iter()
            .map(|(_, device)| device.label())
            .collect::<Vec<_>>()
            .join(", ")
    );
    for (_, device) in &devices {
        if let Some(name) = device.device_name() {
            println!("  device.{}: {name}", device.label());
        }
    }
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    println!("  vendor_baselines: Apple Accelerate CBLAS (dense), Apple Accelerate Sparse BLAS");
    #[cfg(not(all(target_os = "macos", feature = "accelerate")))]
    println!(
        "  unavailable.vendor_baselines: Apple Accelerate requires macOS with `--features accelerate`; using portable Dense CPU (ref)"
    );

    for &n in &sizes {
        for (d_idx, &density) in DENSITIES.iter().enumerate() {
            let seed = SEED_BASE ^ ((n as u64) << 8) ^ (d_idx as u64);
            let (csr, weights, dense) = build_sparse_and_dense(n, density, seed);
            let row_nnz = max_row_nnz(&csr);

            for &n_vec in BATCHES {
                let mut x_rng = Rng::new(seed ^ ((n_vec as u64) << 32));
                let x: Vec<f32> = (0..n * n_vec).map(|_| x_rng.next_f32() - 0.5).collect();
                let initial: Vec<f32> = (0..n * n_vec)
                    .map(|idx| 0.25 + (idx % 17) as f32 * 0.03125)
                    .collect();

                let expected = if n_vec == 1 {
                    reference_spmv(&csr, &weights, &x, &initial)
                } else {
                    reference_spmm(&csr, &weights, &x, n_vec, &initial)
                }
                .unwrap_or_else(|error| panic!("scalar oracle failed: {error}"));

                let term_scale = max_abs_product(&weights, &x)
                    .unwrap_or_else(|error| panic!("term scale failed: {error}"));
                let ref_scale = max_abs_finite("reference output", &expected)
                    .unwrap_or_else(|error| panic!("reference scale failed: {error}"));

                let mut arms: Vec<Arm> = Vec::new();
                for (backend, device) in &devices {
                    let op = device.prepare(&csr, n, &weights).unwrap_or_else(|error| {
                        panic!("{} prepare failed: {error}", device.label())
                    });
                    arms.push(Arm {
                        label: format!("sparsl {}", op.label()),
                        kind: ArmKind::Sparsl {
                            backend: *backend,
                            op: Box::new(op),
                        },
                        is_primary_dense_baseline: false,
                        output: vec![0.0f32; n * n_vec],
                    });
                }

                #[cfg(all(target_os = "macos", feature = "accelerate"))]
                {
                    arms.push(Arm {
                        label: "Accelerate CBLAS (dense)".to_owned(),
                        kind: ArmKind::AccelerateDense,
                        is_primary_dense_baseline: true,
                        output: vec![0.0f32; n * n_vec],
                    });
                    let accel_sparse = accelerate::AccelerateSparse::from_csr(&csr, &weights, n)
                        .unwrap_or_else(|error| panic!("Accelerate Sparse setup failed: {error}"));
                    arms.push(Arm {
                        label: "Accelerate Sparse BLAS".to_owned(),
                        kind: ArmKind::AccelerateSparse(accel_sparse),
                        is_primary_dense_baseline: false,
                        output: vec![0.0f32; n * n_vec],
                    });
                }

                arms.push(Arm {
                    label: "Dense CPU (ref)".to_owned(),
                    kind: ArmKind::DenseCpuRef,
                    is_primary_dense_baseline: !cfg!(all(
                        target_os = "macos",
                        feature = "accelerate"
                    )),
                    output: vec![0.0f32; n * n_vec],
                });

                // Fail-closed parity preflight on every arm before timing.
                for arm in &mut arms {
                    arm.output.copy_from_slice(&initial);
                    arm.run_once(&dense, n, &x, n_vec)
                        .unwrap_or_else(|error| panic!("{} preflight failed: {error}", arm.label));
                    let tol = arm.tolerance(n, row_nnz, term_scale, ref_scale);
                    verify_float_output(&arm.label, &arm.output, &expected, tol).unwrap_or_else(
                        |error| panic!("{} parity verification failed: {error}", arm.label),
                    );
                }

                // Warmup in balanced order.
                for round in 0..config.warmup_rounds {
                    for idx in balanced_arm_order(round, arms.len()) {
                        let arm = &mut arms[idx];
                        std::hint::black_box(
                            time_arm(arm, &dense, n, &x, n_vec, 1)
                                .unwrap_or_else(|error| panic!("warmup failed: {error}")),
                        );
                    }
                }

                // Paired order-balanced sampling.
                let mut samples = vec![Vec::with_capacity(config.sample_rounds); arms.len()];
                for round in 0..config.sample_rounds {
                    for idx in balanced_arm_order(round, arms.len()) {
                        let arm = &mut arms[idx];
                        let ms = time_arm(arm, &dense, n, &x, n_vec, config.iterations)
                            .unwrap_or_else(|error| panic!("sampling failed: {error}"));
                        samples[idx].push(ms);
                    }
                }

                let dense_idx = arms
                    .iter()
                    .position(|arm| arm.is_primary_dense_baseline)
                    .expect("primary dense baseline present");

                let op_name = if n_vec == 1 { "SpMV" } else { "SpMM" };
                println!(
                    "\nn = {n}, density = {:.1}%, nnz = {}, batch = {n_vec} ({op_name}), seed = 0x{seed:X}",
                    density * 100.0,
                    csr.nnz()
                );
                println!(
                    "  {:<28} {:>10} {:>12} {:>11} {:>11} {:>8} {:>6}",
                    "arm",
                    "median ms",
                    "vs dense x",
                    "arm spread",
                    "ratio sprd",
                    "parity",
                    "status"
                );
                println!(
                    "  vs dense x is ({})/arm within the same round; > 1.00x means faster than dense",
                    arms[dense_idx].label
                );
                for (idx, arm) in arms.iter().enumerate() {
                    let stats = SampleStats::from_samples(&samples[idx]).expect("arm stats");
                    let ratio = paired_ratio_stats(&samples[dense_idx], &samples[idx])
                        .expect("paired ratio");
                    let noisy = exceeds_noise_bound(&[stats.spread(), ratio.spread()], max_spread);
                    println!(
                        "  {:<28} {:>10.3} {:>11.2}x {:>11.2} {:>11.2} {:>8} {:>6}",
                        arm.label,
                        stats.median,
                        ratio.median,
                        stats.spread(),
                        ratio.spread(),
                        "PASS",
                        if noisy { "NOISY" } else { "OK" }
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{
        build_sparse_and_dense, dense_cpu_gemm, dense_cpu_gemv, parse_size_list, reference_spmm,
    };
    use crate::support::{reference_spmv, verify_float_output};
    use sparsl::Device;

    #[test]
    fn sparse_and_dense_builders_match_with_unique_columns_per_row() {
        for &n in &[16, 24, 64] {
            let (csr, weights, dense) = build_sparse_and_dense(n, 0.25, 0x1234_5678);
            assert_eq!(dense.len(), n * n);
            let mut nonzeros = 0usize;
            for row in 0..n {
                let start = csr.row_ptr()[row] as usize;
                let end = csr.row_ptr()[row + 1] as usize;
                let mut seen = HashSet::new();
                for edge in start..end {
                    let col = csr.col()[edge] as usize;
                    assert!(seen.insert(col), "duplicate column {col} in row {row}");
                    assert_eq!(dense[row * n + col].to_bits(), weights[edge].to_bits());
                    nonzeros += 1;
                }
            }
            assert_eq!(nonzeros, csr.nnz());
        }
    }

    #[test]
    fn dense_cpu_and_sparsl_match_oracles_for_spmv_and_spmm() {
        let n = 32;
        let (csr, weights, dense) = build_sparse_and_dense(n, 0.125, 0xCAFE_BABE);
        let op = Device::cpu_sequential()
            .prepare(&csr, n, &weights)
            .expect("prepare");

        // SpMV parity
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 2.0).collect();
        let initial: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
        let expected_mv = reference_spmv(&csr, &weights, &x, &initial).expect("ref spmv");
        let mut got_sparse = initial.clone();
        op.spmv(&x, &mut got_sparse).expect("spmv");
        verify_float_output("sparse spmv", &got_sparse, &expected_mv, 0.0).expect("exact");
        let mut got_dense = initial.clone();
        dense_cpu_gemv(&dense, n, &x, &mut got_dense);
        verify_float_output("dense gemv", &got_dense, &expected_mv, 1e-4).expect("bounded");

        // SpMM parity
        let n_vec = 4;
        let xm: Vec<f32> = (0..n * n_vec).map(|i| (i as f32) * 0.03125 - 1.0).collect();
        let init_m: Vec<f32> = (0..n * n_vec).map(|i| (i % 7) as f32 * 0.125).collect();
        let expected_mm = reference_spmm(&csr, &weights, &xm, n_vec, &init_m).expect("ref spmm");
        let mut got_sparse_mm = init_m.clone();
        op.spmm(&xm, n_vec, &mut got_sparse_mm).expect("spmm");
        verify_float_output("sparse spmm", &got_sparse_mm, &expected_mm, 0.0).expect("exact");
        let mut got_dense_mm = init_m.clone();
        dense_cpu_gemm(&dense, n, n_vec, &xm, &mut got_dense_mm);
        verify_float_output("dense gemm", &got_dense_mm, &expected_mm, 1e-4).expect("bounded");
    }

    #[test]
    fn size_list_parser_validates_bounds() {
        assert_eq!(parse_size_list("64, 128, 256"), Ok(vec![64, 128, 256]));
        assert!(parse_size_list("").is_err());
        assert!(parse_size_list("8").is_err());
        assert!(parse_size_list("16384").is_err());
        assert!(parse_size_list("abc").is_err());
    }

    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    #[test]
    fn accelerate_cblas_and_sparse_blas_match_scalar_oracle() {
        let n = 32;
        let (csr, weights, dense) = build_sparse_and_dense(n, 0.125, 0xABCD_1234);
        let accel_sparse =
            super::accelerate::AccelerateSparse::from_csr(&csr, &weights, n).expect("sparse");

        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 2.0).collect();
        let init: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
        let expected_mv = reference_spmv(&csr, &weights, &x, &init).expect("ref spmv");

        let mut got_cblas_mv = init.clone();
        super::accelerate::sgemv(&dense, n, &x, &mut got_cblas_mv).expect("sgemv");
        verify_float_output("cblas_sgemv", &got_cblas_mv, &expected_mv, 1e-4)
            .expect("sgemv parity");

        let mut got_sparse_mv = init.clone();
        accel_sparse
            .spmv(&x, &mut got_sparse_mv)
            .expect("sparse spmv");
        verify_float_output("accelerate sparse spmv", &got_sparse_mv, &expected_mv, 1e-4)
            .expect("sparse spmv parity");

        let n_vec = 4;
        let xm: Vec<f32> = (0..n * n_vec).map(|i| (i as f32) * 0.03125 - 1.0).collect();
        let init_m: Vec<f32> = (0..n * n_vec).map(|i| (i % 7) as f32 * 0.125).collect();
        let expected_mm = reference_spmm(&csr, &weights, &xm, n_vec, &init_m).expect("ref spmm");

        let mut got_cblas_mm = init_m.clone();
        super::accelerate::sgemm(&dense, n, n_vec, &xm, &mut got_cblas_mm).expect("sgemm");
        verify_float_output("cblas_sgemm", &got_cblas_mm, &expected_mm, 1e-4)
            .expect("sgemm parity");

        let mut got_sparse_mm = init_m.clone();
        accel_sparse
            .spmm(&xm, n_vec, &mut got_sparse_mm)
            .expect("sparse spmm");
        verify_float_output("accelerate sparse spmm", &got_sparse_mm, &expected_mm, 1e-4)
            .expect("sparse spmm parity");
    }
}
