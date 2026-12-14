//! Metal `RowKernel` lane-width sweep (1, 8, 32 butterfly, and 32 `simd_sum`).
//!
//! Sweeps 13 uniform CSR shapes (`nnz/row` from 2 to 512) with total non-zeros
//! held near 8M so lane occupancy and memory coalescing vary while total work
//! stays constant. Each timed call encodes 20 back-to-back dispatches into one
//! Metal command buffer so the clock measures kernel execution rather than
//! command-buffer submission overhead.
//!
//! Before timing each shape, every variant (`Scalar`, `Vec8`, `Simd`,
//! `SimdSum`) must pass numerical parity against `CpuSequential` within
//! `tolerance_for_spmv`. Warmup and sampling use paired, order-balanced rounds.
//! Any row whose arm or ratio max/min spread exceeds `SPARSL_BENCH_MAX_SPREAD`
//! (default `1.15`) is flagged `NOISY` and excluded from crossover threshold
//! recommendations.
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
//! `cargo run --release --features metal --example lane_sweep`

mod support;

use std::time::Instant;

use sparsl::backend::MetalLaneVariant;
use sparsl::{tolerance_for_spmv, Backend, Csr, Device, Rng, SparseOp};
use support::{
    balanced_arm_order, env_bounded_count, env_max_spread, exceeds_noise_bound, max_abs_finite,
    max_abs_product, max_row_nnz, milliseconds_per_iteration, paired_ratio_stats,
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

const VARIANTS: [MetalLaneVariant; 4] = [
    MetalLaneVariant::Scalar,
    MetalLaneVariant::Vec8,
    MetalLaneVariant::Simd,
    MetalLaneVariant::SimdSum,
];

fn build_shape(target_nnz: usize, nnz_per_row: usize, ncols: usize) -> (Csr, Vec<f32>, Vec<f32>) {
    assert!(nnz_per_row > 0, "nnz_per_row must be positive");
    assert!(ncols >= nnz_per_row, "ncols must be >= nnz_per_row");
    let nrows = (target_nnz / nnz_per_row).max(1);
    let mut rng = Rng::new(SEED_BASE ^ (nnz_per_row as u64));
    let mut adj: Vec<Vec<u32>> = vec![Vec::with_capacity(nnz_per_row); nrows];
    // Odd stride coprime to power-of-two `ncols` so columns within a row are
    // distinct and spread across `x`.
    let stride = 17usize;
    for (r, row) in adj.iter_mut().enumerate() {
        let base = (r.wrapping_mul(31)) % ncols;
        for i in 0..nnz_per_row {
            row.push(((base + i * stride) % ncols) as u32);
        }
    }
    let csr = Csr::from_adjacency(&adj);
    let weights = (0..csr.nnz()).map(|_| rng.next_f32() - 0.5).collect();
    let x = (0..ncols).map(|_| rng.next_f32() - 0.5).collect();
    (csr, weights, x)
}

fn time_variant_dispatches(
    op: &SparseOp,
    variant: MetalLaneVariant,
    dispatches_per_cb: usize,
    x: &[f32],
    output: &mut [f32],
    iterations: usize,
) -> Result<f64, String> {
    let start = Instant::now();
    for _ in 0..iterations {
        output.fill(0.0);
        op.bench_metal_spmv_dispatches(variant, dispatches_per_cb, x, output)
            .map_err(|error| format!("{} dispatch failed: {error}", variant.label()))?;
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
    simd_sum_vs_l32_median: f64,
    noisy: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CrossoverSummary {
    vec8_crossover: Option<usize>,
    simd_crossover: Option<usize>,
    max_simd_sum_deviation_pct: Option<f64>,
    noisy_rows: usize,
}

fn summarize_crossovers(rows: &[RowSummary]) -> CrossoverSummary {
    let mut vec8_crossover = None;
    let mut simd_crossover = None;
    let mut max_dev: Option<f64> = None;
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
        let dev_pct = (row.simd_sum_vs_l32_median - 1.0).abs() * 100.0;
        max_dev = Some(match max_dev {
            Some(prev) => prev.max(dev_pct),
            None => dev_pct,
        });
    }

    CrossoverSummary {
        vec8_crossover,
        simd_crossover,
        max_simd_sum_deviation_pct: max_dev,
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

    // Fail closed: never substitute CPU execution under a Metal lane sweep.
    let metal = match Device::try_new(Backend::Metal) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("lane_sweep requires Metal GPU: {error}");
            std::process::exit(1);
        }
    };
    let cpu_ref = Device::cpu_sequential();

    support::print_provenance("lane_sweep", config);
    println!(
        "  workload: nnz_per_row={NNZ_PER_ROW:?}, target_nnz={target_nnz}, ncols={NCOLS}, seed=0x{SEED_BASE:X}^nnz_per_row"
    );
    println!(
        "  dispatches_per_command_buffer: {dispatches_per_cb} (timed ms is per individual dispatch)"
    );
    println!("  noise_bound: max_spread={max_spread:.2} (rows above this are flagged NOISY)");
    println!("  backend.target: {}", metal.label());
    if let Some(name) = metal.device_name() {
        println!("  device.{}: {name}", metal.label());
    }
    println!("  backend.parity_oracle: {}", cpu_ref.label());
    println!();
    println!(
        "{:>7} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>9} {:>8} {:>6}",
        "nnz/row",
        "nrows",
        "l1 ms",
        "l8 ms",
        "l32 ms",
        "ssum ms",
        "l8/l1 x",
        "l32/l1 x",
        "l32/l8 x",
        "ssum/l32",
        "max_sprd",
        "parity",
        "status"
    );
    println!(
        "  ratios > 1.00x mean the numerator tier is faster than the denominator tier; ssum/l32 near 1.00 means parity with butterfly"
    );

    let mut summaries = Vec::with_capacity(NNZ_PER_ROW.len());

    for &nnz_per_row in NNZ_PER_ROW {
        let (csr, weights, x) = build_shape(target_nnz, nnz_per_row, NCOLS);
        let nrows = csr.nrows();
        let initial: Vec<f32> = (0..nrows)
            .map(|row| 0.25 + (row % 17) as f32 * 0.03125)
            .collect();

        let cpu_op = cpu_ref
            .prepare(&csr, NCOLS, &weights)
            .unwrap_or_else(|error| panic!("{} prepare failed: {error}", cpu_ref.label()));
        let mut expected = initial.clone();
        cpu_op
            .spmv(&x, &mut expected)
            .unwrap_or_else(|error| panic!("{} spmv failed: {error}", cpu_ref.label()));

        let term_scale = max_abs_product(&weights, &x)
            .unwrap_or_else(|error| panic!("preflight scale failed: {error}"));
        let ref_scale = max_abs_finite("CpuSequential reference", &expected)
            .unwrap_or_else(|error| panic!("preflight ref scale failed: {error}"));
        let tolerance = tolerance_for_spmv(max_row_nnz(&csr), term_scale, ref_scale);

        let metal_op = metal
            .prepare(&csr, NCOLS, &weights)
            .unwrap_or_else(|error| panic!("{} prepare failed: {error}", metal.label()));

        // Fail-closed parity verification on every variant before timing.
        let mut output = vec![0.0f32; nrows];
        for variant in VARIANTS {
            output.copy_from_slice(&initial);
            metal_op
                .bench_metal_spmv_dispatches(variant, 1, &x, &mut output)
                .unwrap_or_else(|error| {
                    panic!(
                        "nnz/row={nnz_per_row} {} parity dispatch failed: {error}",
                        variant.label()
                    )
                });
            verify_float_output(
                &format!("nnz/row={nnz_per_row} {}", variant.label()),
                &output,
                &expected,
                tolerance,
            )
            .unwrap_or_else(|error| panic!("parity verification failed: {error}"));
        }

        // Balanced warmup across all 4 variants.
        for round in 0..config.warmup_rounds {
            for arm in balanced_arm_order(round, VARIANTS.len()) {
                std::hint::black_box(
                    time_variant_dispatches(
                        &metal_op,
                        VARIANTS[arm],
                        dispatches_per_cb,
                        &x,
                        &mut output,
                        1,
                    )
                    .unwrap_or_else(|error| panic!("warmup failed: {error}")),
                );
            }
        }

        // Paired, order-balanced sampling rounds.
        let mut samples = vec![Vec::with_capacity(config.sample_rounds); VARIANTS.len()];
        for round in 0..config.sample_rounds {
            for arm in balanced_arm_order(round, VARIANTS.len()) {
                let ms = time_variant_dispatches(
                    &metal_op,
                    VARIANTS[arm],
                    dispatches_per_cb,
                    &x,
                    &mut output,
                    config.iterations,
                )
                .unwrap_or_else(|error| panic!("sampling failed: {error}"));
                samples[arm].push(ms);
            }
        }

        let s_l1 = SampleStats::from_samples(&samples[0]).expect("l1 samples");
        let s_l8 = SampleStats::from_samples(&samples[1]).expect("l8 samples");
        let s_l32 = SampleStats::from_samples(&samples[2]).expect("l32 samples");
        let s_ssum = SampleStats::from_samples(&samples[3]).expect("simd_sum samples");

        let r_l8_vs_l1 = paired_ratio_stats(&samples[0], &samples[1]).expect("l8 vs l1");
        let r_l32_vs_l1 = paired_ratio_stats(&samples[0], &samples[2]).expect("l32 vs l1");
        let r_l32_vs_l8 = paired_ratio_stats(&samples[1], &samples[2]).expect("l32 vs l8");
        let r_ssum_vs_l32 = paired_ratio_stats(&samples[2], &samples[3]).expect("simd_sum vs l32");

        let row_spreads = [
            s_l1.spread(),
            s_l8.spread(),
            s_l32.spread(),
            s_ssum.spread(),
            r_l8_vs_l1.spread(),
            r_l32_vs_l1.spread(),
            r_l32_vs_l8.spread(),
            r_ssum_vs_l32.spread(),
        ];
        let worst_spread = row_spreads
            .iter()
            .copied()
            .fold(0.0f64, |acc, v| acc.max(v));
        let noisy = exceeds_noise_bound(&row_spreads, max_spread);

        println!(
            "{:>7} {:>8} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>8.2}x {:>7.2}x {:>7.2}x {:>8.3}x {:>9.2} {:>8} {:>6}",
            nnz_per_row,
            nrows,
            s_l1.median,
            s_l8.median,
            s_l32.median,
            s_ssum.median,
            r_l8_vs_l1.median,
            r_l32_vs_l1.median,
            r_l32_vs_l8.median,
            r_ssum_vs_l32.median,
            worst_spread,
            "PASS",
            if noisy { "NOISY" } else { "OK" }
        );

        summaries.push(RowSummary {
            nnz_per_row,
            l8_vs_l1_median: r_l8_vs_l1.median,
            l32_vs_l8_median: r_l32_vs_l8.median,
            simd_sum_vs_l32_median: r_ssum_vs_l32.median,
            noisy,
        });
    }

    let summary = summarize_crossovers(&summaries);
    println!("\ncrossover summary (clean rows only, max_spread <= {max_spread:.2}):");
    println!(
        "  Vec8 > Scalar first clean nnz/row: {:?} (current VEC_ROW_MIN_MEAN_NNZ = {CURRENT_VEC_ROW_MIN_MEAN_NNZ})",
        summary.vec8_crossover
    );
    println!(
        "  Simd > Vec8   first clean nnz/row: {:?} (current SIMD_ROW_MIN_MEAN_NNZ = {CURRENT_SIMD_ROW_MIN_MEAN_NNZ})",
        summary.simd_crossover
    );
    match summary.max_simd_sum_deviation_pct {
        Some(pct) => println!(
            "  simd_sum vs 32-lane butterfly max deviation: {pct:.2}% (within 2% claim: {})",
            pct <= 2.0
        ),
        None => println!("  simd_sum vs 32-lane butterfly: no clean rows available"),
    }
    println!(
        "  noisy rows flagged: {} / {}",
        summary.noisy_rows,
        summaries.len()
    );
}

#[cfg(test)]
mod tests {
    use super::{build_shape, summarize_crossovers, CrossoverSummary, RowSummary, NNZ_PER_ROW};

    #[test]
    fn thirteen_shapes_are_deterministic_and_within_column_bounds() {
        assert_eq!(NNZ_PER_ROW.len(), 13);
        assert_eq!(NNZ_PER_ROW[0], 2);
        assert_eq!(NNZ_PER_ROW[12], 512);

        let (csr_a, w_a, x_a) = build_shape(8_192, 16, 1_024);
        let (csr_b, w_b, x_b) = build_shape(8_192, 16, 1_024);
        assert_eq!(csr_a.nrows(), 512);
        assert_eq!(csr_a.nnz(), 8_192);
        assert_eq!(csr_a.row_ptr(), csr_b.row_ptr());
        assert_eq!(csr_a.col(), csr_b.col());
        assert_eq!(w_a, w_b);
        assert_eq!(x_a, x_b);
        assert!(csr_a.col().iter().all(|&c| (c as usize) < 1_024));
    }

    #[test]
    fn noisy_rows_are_excluded_from_crossover_threshold_summary() {
        let rows = vec![
            RowSummary {
                nnz_per_row: 8,
                l8_vs_l1_median: 1.50,
                l32_vs_l8_median: 0.70,
                simd_sum_vs_l32_median: 1.10,
                noisy: true,
            },
            RowSummary {
                nnz_per_row: 12,
                l8_vs_l1_median: 1.05,
                l32_vs_l8_median: 0.80,
                simd_sum_vs_l32_median: 1.01,
                noisy: false,
            },
            RowSummary {
                nnz_per_row: 64,
                l8_vs_l1_median: 1.31,
                l32_vs_l8_median: 1.02,
                simd_sum_vs_l32_median: 0.99,
                noisy: false,
            },
        ];

        let summary = summarize_crossovers(&rows);
        assert_eq!(
            summary,
            CrossoverSummary {
                vec8_crossover: Some(12),
                simd_crossover: Some(64),
                max_simd_sum_deviation_pct: Some(1.0000000000000009),
                noisy_rows: 1,
            }
        );
    }
}
