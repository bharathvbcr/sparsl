//! Paired A/B: `MTLSharedEvent` completion wait versus doubling-sleep polling.
//!
//! Tests the historical claim in `README.md` (1.02-1.28x median call time for
//! doubling-sleep polling relative to `MTLSharedEvent` across 64K-20M
//! non-zeros) using identical Metal kernel dispatch, bounded completion
//! timeout, and quarantine semantics under both strategies:
//! - Arm A (`MTLSharedEvent`): 100 us spin followed by
//!   `waitUntilSignaledValue:timeoutMS:`.
//! - Arm B (`DoublingSleepPoll`): 100 us spin followed by 10 us..=1 ms
//!   doubling-sleep polling.
//!
//! Before timing each shape, both strategies must produce bit-identical output
//! on Metal and match `reference_spmv` within `tolerance_for_spmv`. Warmup and
//! sampling use paired, order-balanced rounds.
//!
//! Environment overrides (all bounded):
//! - `SPARSL_BENCH_WARMUP_ROUNDS` (0..=16, default 4)
//! - `SPARSL_BENCH_ROUNDS` (even 4..=32, default 8)
//! - `SPARSL_BENCH_ITERS` (1..=100, default 10)
//! - `SPARSL_BENCH_MAX_SPREAD` (1.01..=10.0, default 1.20)
//! - `SPARSL_BENCH_WAIT_SIZES` (comma-separated square dimensions in 64..=25000)
//!
//! Run on Apple Silicon:
//! `cargo run --release --features metal,bench-hooks --example wait_strategy_ab`

mod support;

use std::env;

use sparsl::backend::MetalWaitStrategy;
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
const SEED_BASE: u64 = 0xFA17_574A;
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
    match env::var("SPARSL_BENCH_WAIT_SIZES") {
        Err(env::VarError::NotPresent) => Ok(DEFAULT_SIZES.to_vec()),
        Err(env::VarError::NotUnicode(_)) => {
            Err("SPARSL_BENCH_WAIT_SIZES is not valid Unicode".to_owned())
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
            .map_err(|_| format!("SPARSL_BENCH_WAIT_SIZES entry {trimmed:?} is not an integer"))?;
        if !(MIN_SIZE..=MAX_SIZE).contains(&n) {
            return Err(format!(
                "SPARSL_BENCH_WAIT_SIZES entry {n} must be in {MIN_SIZE}..={MAX_SIZE}"
            ));
        }
        sizes.push(n);
    }
    if sizes.is_empty() {
        return Err("SPARSL_BENCH_WAIT_SIZES must list at least one size".to_owned());
    }
    Ok(sizes)
}

fn main() {
    let config = BenchConfig::from_env(DEFAULT_ITERS, MAX_ITERS).unwrap_or_else(|error| {
        eprintln!("wait_strategy_ab configuration error: {error}");
        std::process::exit(2);
    });
    let sizes = parse_sizes_from_env().unwrap_or_else(|error| {
        eprintln!("wait_strategy_ab configuration error: {error}");
        std::process::exit(2);
    });
    let max_spread = env_max_spread(DEFAULT_MAX_SPREAD).unwrap_or_else(|error| {
        eprintln!("wait_strategy_ab configuration error: {error}");
        std::process::exit(2);
    });

    let device = match Device::try_new(Backend::Metal) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("wait_strategy_ab requires Metal GPU and refuses to fall back: {error}");
            std::process::exit(1);
        }
    };

    support::print_provenance("wait_strategy_ab", config);
    println!("  workload: sizes={sizes:?}, density={DENSITY}, seed=0x{SEED_BASE:X}^n");
    println!("  noise_bound: max_spread={max_spread:.2} (rows above this are flagged NOISY)");
    println!("  device: {}", device.label());
    if let Some(name) = device.device_name() {
        println!("  device_name: {name}");
    }

    println!(
        "\n{:>7} {:>10} {:>12} {:>12} {:>10} {:>10} {:>10} {:>6} {:>6}",
        "n", "nnz", "event ms", "poll ms", "poll/evt", "arm sprd", "rat sprd", "parity", "status"
    );
    println!("  poll/evt is paired (DoublingSleepPoll / MTLSharedEvent) within the same round; > 1.00x means event wait wins");

    for &n in &sizes {
        let (csr, weights, x) = build_workload(n);
        let op = device
            .prepare(&csr, n, &weights)
            .unwrap_or_else(|error| panic!("Metal prepare failed at n={n}: {error}"));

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

        let mut y_event = initial.clone();
        op.bench_metal_spmv_with_wait_strategy(MetalWaitStrategy::SharedEvent, &x, &mut y_event)
            .unwrap_or_else(|error| {
                panic!(
                    "{} preflight failed: {error}",
                    MetalWaitStrategy::SharedEvent.label()
                )
            });
        verify_float_output(
            MetalWaitStrategy::SharedEvent.label(),
            &y_event,
            &expected,
            tol,
        )
        .unwrap_or_else(|error| panic!("SharedEvent parity failed: {error}"));

        let mut y_poll = initial;
        op.bench_metal_spmv_with_wait_strategy(
            MetalWaitStrategy::DoublingSleepPoll,
            &x,
            &mut y_poll,
        )
        .unwrap_or_else(|error| {
            panic!(
                "{} preflight failed: {error}",
                MetalWaitStrategy::DoublingSleepPoll.label()
            )
        });
        verify_float_output("poll vs event", &y_poll, &y_event, 0.0)
            .unwrap_or_else(|error| panic!("wait strategy bit-identity failed: {error}"));

        // Bounded warmup in balanced order.
        for round in 0..config.warmup_rounds {
            for arm in balanced_arm_order(round, 2) {
                if arm == 0 {
                    std::hint::black_box(
                        time_zeroed_output(&mut y_event, 1, |out| {
                            op.bench_metal_spmv_with_wait_strategy(
                                MetalWaitStrategy::SharedEvent,
                                &x,
                                out,
                            )
                        })
                        .expect("warmup event wait"),
                    );
                } else {
                    std::hint::black_box(
                        time_zeroed_output(&mut y_poll, 1, |out| {
                            op.bench_metal_spmv_with_wait_strategy(
                                MetalWaitStrategy::DoublingSleepPoll,
                                &x,
                                out,
                            )
                        })
                        .expect("warmup sleep poll"),
                    );
                }
            }
        }

        // Paired order-balanced sampling.
        let mut event_samples = Vec::with_capacity(config.sample_rounds);
        let mut poll_samples = Vec::with_capacity(config.sample_rounds);
        for round in 0..config.sample_rounds {
            for arm in balanced_arm_order(round, 2) {
                if arm == 0 {
                    event_samples.push(
                        time_zeroed_output(&mut y_event, config.iterations, |out| {
                            op.bench_metal_spmv_with_wait_strategy(
                                MetalWaitStrategy::SharedEvent,
                                &x,
                                out,
                            )
                        })
                        .expect("sample event wait"),
                    );
                } else {
                    poll_samples.push(
                        time_zeroed_output(&mut y_poll, config.iterations, |out| {
                            op.bench_metal_spmv_with_wait_strategy(
                                MetalWaitStrategy::DoublingSleepPoll,
                                &x,
                                out,
                            )
                        })
                        .expect("sample sleep poll"),
                    );
                }
            }
        }

        let evt_stats = SampleStats::from_samples(&event_samples).expect("event stats");
        let poll_stats = SampleStats::from_samples(&poll_samples).expect("poll stats");
        let ratio = paired_ratio_stats(&poll_samples, &event_samples).expect("paired ratio");
        let arm_spread = evt_stats.spread().max(poll_stats.spread());
        let noisy = exceeds_noise_bound(&[arm_spread, ratio.spread()], max_spread);

        println!(
            "{:>7} {:>10} {:>12.3} {:>12.3} {:>9.2}x {:>10.2} {:>10.2} {:>6} {:>6}",
            n,
            csr.nnz(),
            evt_stats.median,
            poll_stats.median,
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
