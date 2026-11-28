# Quickstart: 001 - Deterministic Sparse and Scan Kernels with Fail-Closed Backends

All commands run from the repository root (`/Users/bharath/Code/research/sparsl`). Use `--manifest-path` and `--project-root` with absolute paths when running from elsewhere.

## Verification Commands

Validate the specification (needs the `devcouncil` binary on `PATH`):

```bash
devcouncil spec validate 001-sparse-scan-kernels --strict --json --project-root /Users/bharath/Code/research/sparsl
devcouncil spec validate --all --strict
```

CPU-only suite (runs anywhere; has no GPU arm):

```bash
cargo test --release --all-targets
cargo test --release --doc
```

Metal suite on Apple silicon (the form `scripts/ci_local.sh` uses):

```bash
MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  cargo test --features metal --release --all-targets -- --test-threads=1
```

Raise the randomized differential lane (bounded `1..=1000000`):

```bash
PROPTEST_CASES=5000 cargo test --release --features metal --test differential
```

Whole local gate:

```bash
./scripts/ci_local.sh
```

## Minimal Program

`examples/readme.rs` is the README program. Without `--features metal` it prints the honesty invariant working:

```bash
cargo run --release --example readme
```

The expected output is a line `falling back to CPU: backend ... is unavailable: sparsl was built without the metal cargo feature` followed by `ran on CPU parallel (rayon)`.

## Benchmarks

The five crossover examples need `--features metal`. They check every arm against an oracle before timing and print provenance:

```bash
cargo run --release --features metal --example crossover
```

Run them from a clean checkout under acceptable load; the README tables are historical and have no committed log.
