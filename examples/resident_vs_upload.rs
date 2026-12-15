//! Paired A/B: resident prepared weights versus per-call weight upload on Metal.
//!
//! Tests the historical claim in `README.md` (~3.00x speedup at 20,000 rows /
//! 20M non-zeros, 3.03 ms to 1.01 ms) across 64K-20M non-zeros by comparing:
//! - Arm A (`resident`): `op.spmv(&x, &mut y)` with weights already resident on
//!   the Metal operator.
//! - Arm B (`upload+spmv`): `op.set_weights(&weights)` followed by
//!   `op.spmv(&x, &mut y)` on every timed iteration.
//!
//! Before timing each shape, both arms must produce bit-identical results on
//! Metal and match `reference_spmv` within `tolerance_for_spmv`. Warmup and
//! sampling use paired, order-balanced rounds.
//!
//! Environment overrides (all bounded):
//! - `SPARSL_BENCH_WARMUP_ROUNDS` (0..=16, default 4)
//! - `SPARSL_BENCH_ROUNDS` (even 4..=32, default 8)
//! - `SPARSL_BENCH_ITERS` (1..=100, default 10)
//! - `SPARSL_BENCH_MAX_SPREAD` (1.01..=10.0, default 1.20)
//! - `SPARSL_BENCH_RESIDENT_SIZES` (comma-separated square dimensions in 64..=25000)
//!
//! Run on Apple Silicon:
//! `cargo run --release --features metal --example resident_vs_upload`

mod support;

use std::env;

use sparsl::{tolerance_for_spmv, Backend, Csr, Device, Rng};
use support::{
    balanced_arm_order, env_max_spread, exceeds_noise_bound, max_abs_finite, max_abs_product,
    max_row_nnz, paired_ratio_stats, reference_spmv, time_zeroed_output, verify_float_output,
    BenchConfig, SampleStats,
};

// At 5% density these span ~64.5K, 1.25M, 5M, and 20M non-zeros.
const DEFAULT_SIZES: &[usize] = &[1_132, 5_000, 10_000, 20_000];
const MIN_SIZE: usize = 64;
const MAX_SIZE: usize = 25_000;
const DENSITY: f32 = 0.05;
const SEED_BASE: u64 = 0x5E51_DE47;
const DEFAULT_ITERS: usize = 10;
const MAX_ITERS: usize = 100;
const DEFAULT_MAX_SPREAD: f64 = 1.20;

fn build_workload(n: usize) -> (Csr, Vec<f32>, Vec<f32>) {
    let nnz_per_row = (((n as f32) * DENSITY).round() as usize).clamp(1, n);
    let mut adj: Vec<Vec<u32>> = vec![Vec::with_capacity(nnz_per_row); n];
    for (r, row) in adj.iter_mut().enumerate() {
        for i in 0..nnz_per_row {
            row.push(((r + i * 3) % n) as u32);
        }
    }
    let csr = Csr::from_adjacency(&adj);
    let mut rng = Rng::new(SEED_BASE ^ (n as u64));
    let weights = (0..csr.nnz()).map(|_| rng.next_f32() - 0.5).collect();
    let x = (0..n).map(|_| rng.next_f32() - 0.5).collect();
    (csr, weights, x)
}

fn parse_sizes_from_env() -> Result<Vec<usize>, String> {
    match env::var("SPARSL_BENCH_RESIDENT_SIZES") {
        Err(env::VarError::NotPresent) => Ok(DEFAULT_SIZES.to_vec()),
        Err(env::VarError::NotUnicode(_)) => {
            Err("SPARSL_BENCH_RESIDENT_SIZES is not valid Unicode".to_owned())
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
        let n = trimmed.parse::<usize>().map_err(|_| {
            format!("SPARSL_BENCH_RESIDENT_SIZES entry {trimmed:?} is not an integer")
        })?;
        if !(MIN_SIZE..=MAX_SIZE).contains(&n) {
            return Err(format!(
                "SPARSL_BENCH_RESIDENT_SIZES entry {n} must be in {MIN_SIZE}..={MAX_SIZE}"
            ));
        }
        sizes.push(n);
    }
    if sizes.is_empty() {
        return Err("SPARSL_BENCH_RESIDENT_SIZES must list at least one size".to_owned());
    }
    Ok(sizes)
}

fn main() {
    let config = BenchConfig::from_env(DEFAULT_ITERS, MAX_ITERS).unwrap_or_else(|error| {
        eprintln!("resident_vs_upload configuration error: {error}");
        std::process::exit(2);
    });
    let sizes = parse_sizes_from_env().unwrap_or_else(|error| {
        eprintln!("resident_vs_upload configuration error: {error}");
        std::process::exit(2);
    });
    let max_spread = env_max_spread(DEFAULT_MAX_SPREAD).unwrap_or_else(|error| {
        eprintln!("resident_vs_upload configuration error: {error}");
        std::process::exit(2);
    });

    let device = match Device::try_new(Backend::Metal) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("resident_vs_upload requires Metal GPU and refuses to fall back: {error}");
            std::process::exit(1);
        }
    };

    support::print_provenance("resident_vs_upload", config);
    println!("  workload: sizes={sizes:?}, density={DENSITY}, seed=0x{SEED_BASE:X}^n");
    println!("  noise_bound: max_spread={max_spread:.2} (rows above this are flagged NOISY)");
    println!("  device: {}", device.label());
    if let Some(name) = device.device_name() {
        println!("  device_name: {name}");
    }

    println!(
        "\n{:>7} {:>10} {:>8} {:>12} {:>12} {:>10} {:>10} {:>10} {:>6} {:>6}",
        "n",
        "nnz",
        "wt MB",
        "resident ms",
        "upload+spmv",
        "speedup",
        "arm sprd",
        "rat sprd",
        "parity",
        "status"
    );
    println!("  speedup is paired (upload+spmv / resident) within the same round; > 1.00x means resident wins");

    for &n in &sizes {
        let (csr, weights, x) = build_workload(n);
        let op_resident = device
            .prepare(&csr, n, &weights)
            .unwrap_or_else(|error| panic!("Metal prepare (resident) failed at n={n}: {error}"));
        let mut op_upload = device
            .prepare(&csr, n, &weights)
            .unwrap_or_else(|error| panic!("Metal prepare (upload) failed at n={n}: {error}"));

        let initial: Vec<f32> = (0..n)
            .map(|row| 0.25 + (row % 17) as f32 * 0.03125)
            .collect();
        let expected = reference_spmv(&csr, &weights, &x, &initial)
            .unwrap_or_else(|error| panic!("scalar oracle failed: {error}"));
        let term_scale = max_abs_product(&weights, &x)
            .unwrap_or_else(|error| panic!("term scale failed: {error}"));
        let ref_scale = max_abs_finite("reference output", &expected)
            .unwrap_or_else(|error| panic!("reference scale failed: {error}"));
        let tol = tolerance_for_spmv(max_row_nnz(&csr), term_scale, ref_scale);

        let mut y_res = initial.clone();
        op_resident
            .spmv(&x, &mut y_res)
            .unwrap_or_else(|error| panic!("resident preflight failed: {error}"));
        verify_float_output("resident", &y_res, &expected, tol)
            .unwrap_or_else(|error| panic!("resident parity failed: {error}"));

        let mut y_upl = initial;
        op_upload
            .set_weights(&weights)
            .unwrap_or_else(|error| panic!("upload preflight set_weights failed: {error}"));
        op_upload
            .spmv(&x, &mut y_upl)
            .unwrap_or_else(|error| panic!("upload preflight spmv failed: {error}"));
        verify_float_output("upload+spmv vs resident", &y_upl, &y_res, 0.0)
            .unwrap_or_else(|error| panic!("resident vs upload bit-identity failed: {error}"));

        // Bounded warmup in balanced order.
        for round in 0..config.warmup_rounds {
            for arm in balanced_arm_order(round, 2) {
                if arm == 0 {
                    std::hint::black_box(
                        time_zeroed_output(&mut y_res, 1, |out| op_resident.spmv(&x, out))
                            .expect("warmup resident"),
                    );
                } else {
                    std::hint::black_box(
                        time_zeroed_output(&mut y_upl, 1, |out| {
                            op_upload.set_weights(&weights)?;
                            op_upload.spmv(&x, out)
                        })
                        .expect("warmup upload+spmv"),
                    );
                }
            }
        }

        // Paired order-balanced sampling.
        let mut resident_samples = Vec::with_capacity(config.sample_rounds);
        let mut upload_samples = Vec::with_capacity(config.sample_rounds);
        for round in 0..config.sample_rounds {
            for arm in balanced_arm_order(round, 2) {
                if arm == 0 {
                    resident_samples.push(
                        time_zeroed_output(&mut y_res, config.iterations, |out| {
                            op_resident.spmv(&x, out)
                        })
                        .expect("sample resident"),
                    );
                } else {
                    upload_samples.push(
                        time_zeroed_output(&mut y_upl, config.iterations, |out| {
                            op_upload.set_weights(&weights)?;
                            op_upload.spmv(&x, out)
                        })
                        .expect("sample upload+spmv"),
                    );
                }
            }
        }

        let res_stats = SampleStats::from_samples(&resident_samples).expect("resident stats");
        let upl_stats = SampleStats::from_samples(&upload_samples).expect("upload stats");
        let ratio = paired_ratio_stats(&upload_samples, &resident_samples).expect("paired ratio");
        let arm_spread = res_stats.spread().max(upl_stats.spread());
        let noisy = exceeds_noise_bound(&[arm_spread, ratio.spread()], max_spread);
        let weights_mb = (csr.nnz() * std::mem::size_of::<f32>()) as f64 / (1024.0 * 1024.0);

        println!(
            "{:>7} {:>10} {:>8.2} {:>12.3} {:>12.3} {:>9.2}x {:>10.2} {:>10.2} {:>6} {:>6}",
            n,
            csr.nnz(),
            weights_mb,
            res_stats.median,
            upl_stats.median,
            ratio.median,
            arm_spread,
            ratio.spread(),
            "PASS",
            if noisy { "NOISY" } else { "OK" }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{build_workload, parse_size_list, DEFAULT_SIZES};

    #[test]
    fn default_sizes_span_64k_to_20m_nonzeros() {
        let (csr_min, _, _) = build_workload(DEFAULT_SIZES[0]);
        assert!(csr_min.nnz() >= 64_000 && csr_min.nnz() <= 70_000);
        assert_eq!(*DEFAULT_SIZES.last().unwrap(), 20_000);
    }

    #[test]
    fn size_list_parser_validates_bounds() {
        assert_eq!(parse_size_list("128, 512"), Ok(vec![128, 512]));
        assert!(parse_size_list("").is_err());
        assert!(parse_size_list("32").is_err());
        assert!(parse_size_list("30000").is_err());
        assert!(parse_size_list("bad").is_err());
    }
}
