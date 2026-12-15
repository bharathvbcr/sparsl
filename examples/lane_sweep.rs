//! Metal `RowKernel` lane-width sweep (1, 8, and 32 lanes per line).
//!
//! Sweeps 13 uniform CSR shapes (`nnz/row` from 2 to 512) with total non-zeros
//! held near 8M so lane occupancy and memory coalescing vary while total work
//! stays constant. Each timed call encodes 20 back-to-back dispatches into one
//! Metal command buffer so the clock measures kernel execution rather than
//! command-buffer submission overhead.
//!
//! Before timing each shape, the harness verifies:
//! 1. Production `RowKernel::for_shape` selects the expected tier for the shape
//!    (`Scalar` below 12, `Vec8` for 12..64, `Simd` at 64+).
//! 2. Each forced tier (`Scalar`, `Vec8`, `Simd`) reports dispatch-tier parity
//!    (`executed_tier == requested_tier`) and matches `reference_spmv` within
//!    `tolerance_for_spmv`.
//!
//! Warmup and sampling use paired, order-balanced rounds. Any row whose arm or
//! ratio max/min spread exceeds `SPARSL_BENCH_MAX_SPREAD` (default `1.15`) is
//! flagged `NOISY` and excluded from crossover threshold recommendations.
//!
//! Environment overrides (all bounded):
//! - `SPARSL_BENCH_WARMUP_ROUNDS` (0..=16, default 4)
//! - `SPARSL_BENCH_ROUNDS` (even 4..=32, default 8)
//! - `SPARSL_BENCH_ITERS` (1..=100, default 10)
//! - `SPARSL_BENCH_DISPATCHES` (1..=100, default 20)
//! - `SPARSL_BENCH_LANE_NNZ` (1024..=16_000_000, default 8_000_000)
//! - `SPARSL_BENCH_MAX_SPREAD` (1.01..=10.0, default 1.15)
//!
//! Run on Apple Silicon:
//! `cargo run --release --features metal,bench-hooks --example lane_sweep`

mod support;

use std::time::Instant;

use sparsl::backend::MetalRowKernel;
use sparsl::{tolerance_for_spmv, Backend, Csr, Device, Rng, SparseOp};
use support::{
    balanced_arm_order, env_bounded_count, env_max_spread, exceeds_noise_bound, max_abs_finite,
    max_abs_product, max_row_nnz, milliseconds_per_iteration, paired_ratio_stats, reference_spmv,
    verify_float_output, BenchConfig, SampleStats,
};

const NNZ_PER_ROW: &[usize] = &[2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512];
const DEFAULT_TARGET_NNZ: usize = 8_000_000;
const MIN_TARGET_NNZ: usize = 1_024;
const MAX_TARGET_NNZ: usize = 16_000_000;
const NCOLS: usize = 65_536;
const SEED_BASE: u64 = 0x51A4_E001;
const DEFAULT_DISPATCHES: usize = 20;
const MAX_DISPATCHES: usize = 100;
const DEFAULT_ITERS: usize = 10;
const MAX_ITERS: usize = 100;
const DEFAULT_MAX_SPREAD: f64 = 1.15;

const CURRENT_VEC_ROW_MIN_MEAN_NNZ: usize = 12;
const CURRENT_SIMD_ROW_MIN_MEAN_NNZ: usize = 64;

fn expected_production_kernel(mean_nnz: usize) -> MetalRowKernel {
    if mean_nnz < CURRENT_VEC_ROW_MIN_MEAN_NNZ {
        MetalRowKernel::Scalar
    } else if mean_nnz < CURRENT_SIMD_ROW_MIN_MEAN_NNZ {
        MetalRowKernel::Vec8
    } else {
        MetalRowKernel::Simd
    }
}

/// Build a rectangular `(nrows, ncols)` uniform CSR with sorted unique columns
/// per row using `Csr::from_parts` so `nrows > ncols` stays exact.
fn build_shape(
    target_nnz: usize,
    nnz_per_row: usize,
    ncols: usize,
) -> Result<(Csr, Vec<f32>, Vec<f32>), String> {
    if nnz_per_row == 0 {
        return Err("nnz_per_row must be positive".to_owned());
    }
    if ncols < nnz_per_row {
        return Err(format!(
            "ncols ({ncols}) must be >= nnz_per_row ({nnz_per_row})"
        ));
    }
    let nrows = (target_nnz / nnz_per_row).max(1);
    let total_nnz = nrows
        .checked_mul(nnz_per_row)
        .ok_or_else(|| "total nnz overflowed usize".to_owned())?;
    let mut row_ptr = Vec::with_capacity(nrows + 1);
    let mut col = Vec::with_capacity(total_nnz);
    let mut row_cols = Vec::with_capacity(nnz_per_row);
    row_ptr.push(0u32);

    // Odd stride coprime to power-of-two `ncols` so columns within a row are
    // distinct and spread across `x`.
    let stride = 17usize;
    for r in 0..nrows {
        let base = (r.wrapping_mul(31)) % ncols;
        row_cols.clear();
        for i in 0..nnz_per_row {
            row_cols.push(((base + i * stride) % ncols) as u32);
        }
        row_cols.sort_unstable();
        col.extend_from_slice(&row_cols);
        let end = u32::try_from(col.len())
            .map_err(|_| format!("nnz {} overflowed u32 row_ptr", col.len()))?;
        row_ptr.push(end);
    }

    let csr = Csr::from_parts(row_ptr, col, ncols)
        .map_err(|error| format!("Csr::from_parts failed: {error}"))?;
    let mut rng = Rng::new(SEED_BASE ^ (nnz_per_row as u64));
    let weights = (0..csr.nnz()).map(|_| rng.next_f32() - 0.5).collect();
    let x = (0..ncols).map(|_| rng.next_f32() - 0.5).collect();
    Ok((csr, weights, x))
}

fn time_tier_dispatches(
    op: &SparseOp,
    tier: MetalRowKernel,
    dispatches_per_cb: usize,
    x: &[f32],
    output: &mut [f32],
    iterations: usize,
) -> Result<f64, String> {
    let start = Instant::now();
    for _ in 0..iterations {
        output.fill(0.0);
        let executed = op
            .bench_metal_spmv_with_kernel(tier, dispatches_per_cb, x, output)
            .map_err(|error| format!("{} dispatch failed: {error}", tier.label()))?;
        if executed != tier {
            return Err(format!(
                "dispatch-tier parity mismatch: requested {:?}, executed {:?}",
                tier, executed
            ));
        }
    }
    let elapsed = start.elapsed();
    std::hint::black_box(&*output);
    let total_dispatches = iterations
        .checked_mul(dispatches_per_cb)
        .ok_or_else(|| "total dispatch count overflowed usize".to_owned())?;
    Ok(milliseconds_per_iteration(elapsed, total_dispatches))
}

#[derive(Clone, Copy, Debug)]
struct RowSummary {
    nnz_per_row: usize,
    l8_vs_l1_median: f64,
    l32_vs_l8_median: f64,
    noisy: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CrossoverSummary {
    vec8_crossover: Option<usize>,
    simd_crossover: Option<usize>,
    noisy_rows: usize,
}

fn summarize_crossovers(rows: &[RowSummary]) -> CrossoverSummary {
    let mut vec8_crossover = None;
    let mut simd_crossover = None;
    let mut noisy_rows = 0usize;

    for row in rows {
        if row.noisy {
            noisy_rows += 1;
            continue;
        }
        if vec8_crossover.is_none() && row.l8_vs_l1_median > 1.0 {
            vec8_crossover = Some(row.nnz_per_row);
        }
        if simd_crossover.is_none() && row.l32_vs_l8_median > 1.0 {
            simd_crossover = Some(row.nnz_per_row);
        }
    }

    CrossoverSummary {
        vec8_crossover,
        simd_crossover,
        noisy_rows,
    }
}

fn main() {
    let config = BenchConfig::from_env(DEFAULT_ITERS, MAX_ITERS).unwrap_or_else(|error| {
        eprintln!("lane_sweep configuration error: {error}");
        std::process::exit(2);
    });
    let dispatches_per_cb = env_bounded_count(
        "SPARSL_BENCH_DISPATCHES",
        DEFAULT_DISPATCHES,
        1,
        MAX_DISPATCHES,
    )
    .unwrap_or_else(|error| {
        eprintln!("lane_sweep configuration error: {error}");
        std::process::exit(2);
    });
    let target_nnz = env_bounded_count(
        "SPARSL_BENCH_LANE_NNZ",
        DEFAULT_TARGET_NNZ,
        MIN_TARGET_NNZ,
        MAX_TARGET_NNZ,
    )
    .unwrap_or_else(|error| {
        eprintln!("lane_sweep configuration error: {error}");
        std::process::exit(2);
    });
    let max_spread = env_max_spread(DEFAULT_MAX_SPREAD).unwrap_or_else(|error| {
        eprintln!("lane_sweep configuration error: {error}");
        std::process::exit(2);
    });

    let device = match Device::try_new(Backend::Metal) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("lane_sweep requires Metal GPU and refuses to fall back: {error}");
            std::process::exit(1);
        }
    };

    support::print_provenance("lane_sweep", config);
    println!(
        "  workload: target_nnz={target_nnz}, ncols={NCOLS}, nnz_per_row={NNZ_PER_ROW:?}, dispatches_per_cb={dispatches_per_cb}, seed=0x{SEED_BASE:X}^nnz_per_row"
    );
    println!(
        "  production_thresholds: VEC_ROW_MIN_MEAN_NNZ={CURRENT_VEC_ROW_MIN_MEAN_NNZ}, SIMD_ROW_MIN_MEAN_NNZ={CURRENT_SIMD_ROW_MIN_MEAN_NNZ}"
    );
    println!("  noise_bound: max_spread={max_spread:.2} (rows above this are flagged NOISY)");
    println!("  device: {}", device.label());
    if let Some(name) = device.device_name() {
        println!("  device_name: {name}");
    }

    println!(
        "\n{:>7} {:>8} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>10} {:>10} {:>6} {:>6}",
        "nnz/row",
        "prod",
        "1-lane ms",
        "8-lane ms",
        "32-ln ms",
        "8 vs 1",
        "32 vs 1",
        "32 vs 8",
        "arm sprd",
        "rat sprd",
        "parity",
        "status"
    );
    println!(
        "  speedups are paired (denominator_ms / numerator_ms) within the same round; > 1.00x means wider tier wins"
    );

    let mut summaries = Vec::with_capacity(NNZ_PER_ROW.len());

    for &nnz_per_row in NNZ_PER_ROW {
        let (csr, weights, x) = build_shape(target_nnz, nnz_per_row, NCOLS)
            .unwrap_or_else(|error| panic!("shape build failed at nnz/row={nnz_per_row}: {error}"));
        let nrows = csr.nrows();
        let op = device
            .prepare(&csr, NCOLS, &weights)
            .unwrap_or_else(|error| {
                panic!("Metal prepare failed at nnz/row={nnz_per_row}: {error}")
            });

        // Dispatch-tier parity check 1: verify production RowKernel selection.
        let prod_tier = op
            .bench_metal_row_kernel()
            .unwrap_or_else(|error| panic!("row_kernel query failed: {error}"));
        let expected_prod = expected_production_kernel(csr.nnz() / nrows);
        assert_eq!(
            prod_tier, expected_prod,
            "production RowKernel mismatch at nnz/row={nnz_per_row}: got {prod_tier:?}, expected {expected_prod:?}"
        );

        // Dispatch-tier parity check 2: run every tier once on seeded non-zero
        // output, verify executed tier == requested tier, and check against
        // scalar oracle within tolerance_for_spmv.
        let initial: Vec<f32> = (0..nrows)
            .map(|row| 0.25 + (row % 17) as f32 * 0.03125)
            .collect();
        let expected = reference_spmv(&csr, &weights, &x, &initial)
            .unwrap_or_else(|error| panic!("scalar oracle failed: {error}"));
        let term_scale = max_abs_product(&weights, &x)
            .unwrap_or_else(|error| panic!("term scale failed: {error}"));
        let ref_scale = max_abs_finite("reference output", &expected)
            .unwrap_or_else(|error| panic!("reference scale failed: {error}"));
        let tol = tolerance_for_spmv(max_row_nnz(&csr), term_scale, ref_scale);

        let mut output = vec![0.0f32; nrows];
        for tier in MetalRowKernel::ALL {
            output.copy_from_slice(&initial);
            let executed = op
                .bench_metal_spmv_with_kernel(tier, 1, &x, &mut output)
                .unwrap_or_else(|error| {
                    panic!("{} preflight dispatch failed: {error}", tier.label())
                });
            assert_eq!(
                executed, tier,
                "dispatch-tier parity failed at nnz/row={nnz_per_row}: requested {tier:?}, executed {executed:?}"
            );
            verify_float_output(tier.label(), &output, &expected, tol).unwrap_or_else(|error| {
                panic!(
                    "{} numerical parity failed at nnz/row={nnz_per_row}: {error}",
                    tier.label()
                )
            });
        }

        // Bounded warmup in balanced order.
        for round in 0..config.warmup_rounds {
            for idx in balanced_arm_order(round, MetalRowKernel::ALL.len()) {
                let tier = MetalRowKernel::ALL[idx];
                std::hint::black_box(
                    time_tier_dispatches(&op, tier, dispatches_per_cb, &x, &mut output, 1)
                        .unwrap_or_else(|error| panic!("warmup failed: {error}")),
                );
            }
        }

        // Paired order-balanced sampling.
        let mut samples = vec![Vec::with_capacity(config.sample_rounds); MetalRowKernel::ALL.len()];
        for round in 0..config.sample_rounds {
            for idx in balanced_arm_order(round, MetalRowKernel::ALL.len()) {
                let tier = MetalRowKernel::ALL[idx];
                let ms = time_tier_dispatches(
                    &op,
                    tier,
                    dispatches_per_cb,
                    &x,
                    &mut output,
                    config.iterations,
                )
                .unwrap_or_else(|error| panic!("sampling failed: {error}"));
                samples[idx].push(ms);
            }
        }

        let s1 = SampleStats::from_samples(&samples[0]).expect("Scalar stats");
        let s8 = SampleStats::from_samples(&samples[1]).expect("Vec8 stats");
        let s32 = SampleStats::from_samples(&samples[2]).expect("Simd stats");
        let r8_1 = paired_ratio_stats(&samples[0], &samples[1]).expect("8 vs 1 ratio");
        let r32_1 = paired_ratio_stats(&samples[0], &samples[2]).expect("32 vs 1 ratio");
        let r32_8 = paired_ratio_stats(&samples[1], &samples[2]).expect("32 vs 8 ratio");

        let max_arm_spread = s1.spread().max(s8.spread()).max(s32.spread());
        let max_ratio_spread = r8_1.spread().max(r32_1.spread()).max(r32_8.spread());
        let noisy = exceeds_noise_bound(&[max_arm_spread, max_ratio_spread], max_spread);

        let prod_label = match prod_tier {
            MetalRowKernel::Scalar => "Scalar",
            MetalRowKernel::Vec8 => "Vec8",
            MetalRowKernel::Simd => "Simd",
        };
        println!(
            "{:>7} {:>8} {:>9.4} {:>9.4} {:>9.4} {:>7.2}x {:>7.2}x {:>7.2}x {:>10.2} {:>10.2} {:>6} {:>6}",
            nnz_per_row,
            prod_label,
            s1.median,
            s8.median,
            s32.median,
            r8_1.median,
            r32_1.median,
            r32_8.median,
            max_arm_spread,
            max_ratio_spread,
            "PASS",
            if noisy { "NOISY" } else { "OK" }
        );

        summaries.push(RowSummary {
            nnz_per_row,
            l8_vs_l1_median: r8_1.median,
            l32_vs_l8_median: r32_8.median,
            noisy,
        });
    }

    let crossover = summarize_crossovers(&summaries);
    println!("\ncrossover summary (excluding NOISY rows above spread {max_spread:.2}):");
    println!(
        "  observed Vec8 > Scalar first nnz/row: {:?} (current VEC_ROW_MIN_MEAN_NNZ = {CURRENT_VEC_ROW_MIN_MEAN_NNZ})",
        crossover.vec8_crossover
    );
    println!(
        "  observed Simd > Vec8   first nnz/row: {:?} (current SIMD_ROW_MIN_MEAN_NNZ = {CURRENT_SIMD_ROW_MIN_MEAN_NNZ})",
        crossover.simd_crossover
    );
    println!(
        "  noisy rows excluded: {} / {}",
        crossover.noisy_rows,
        summaries.len()
    );
}

#[cfg(test)]
mod tests {
    use super::{
        build_shape, expected_production_kernel, summarize_crossovers, CrossoverSummary,
        RowSummary, NCOLS,
    };
    use sparsl::backend::MetalRowKernel;
    use sparsl::Device;

    #[test]
    fn rectangular_shape_builder_passes_device_prepare_validation() {
        // nrows (2048) > ncols (64): Csr::from_parts preserves explicit ncols.
        let (csr, weights, x) = build_shape(4_096, 2, 64).expect("build shape");
        assert_eq!(csr.nrows(), 2_048);
        assert_eq!(csr.ncols(), 64);
        assert_eq!(csr.nnz(), 4_096);
        assert_eq!(weights.len(), 4_096);
        assert_eq!(x.len(), 64);

        let op = Device::cpu_sequential()
            .prepare(&csr, 64, &weights)
            .expect("prepare accepts rectangular CSR");
        let mut y = vec![0.0f32; csr.nrows()];
        op.spmv(&x, &mut y).expect("spmv");
    }

    #[test]
    fn production_tier_thresholds_match_constants() {
        assert_eq!(expected_production_kernel(2), MetalRowKernel::Scalar);
        assert_eq!(expected_production_kernel(11), MetalRowKernel::Scalar);
        assert_eq!(expected_production_kernel(12), MetalRowKernel::Vec8);
        assert_eq!(expected_production_kernel(63), MetalRowKernel::Vec8);
        assert_eq!(expected_production_kernel(64), MetalRowKernel::Simd);
        assert_eq!(expected_production_kernel(512), MetalRowKernel::Simd);
        assert!(NCOLS >= 512);
    }

    #[test]
    fn crossover_summary_excludes_noisy_rows() {
        let rows = [
            RowSummary {
                nnz_per_row: 8,
                l8_vs_l1_median: 1.50,
                l32_vs_l8_median: 0.70,
                noisy: true,
            },
            RowSummary {
                nnz_per_row: 12,
                l8_vs_l1_median: 1.05,
                l32_vs_l8_median: 0.80,
                noisy: false,
            },
            RowSummary {
                nnz_per_row: 64,
                l8_vs_l1_median: 1.30,
                l32_vs_l8_median: 1.02,
                noisy: false,
            },
        ];
        assert_eq!(
            summarize_crossovers(&rows),
            CrossoverSummary {
                vec8_crossover: Some(12),
                simd_crossover: Some(64),
                noisy_rows: 1,
            }
        );
    }
}
