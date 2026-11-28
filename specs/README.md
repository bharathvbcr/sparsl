# sparsl Specifications

7-layer specifications in the DevCouncil format (`devcouncil spec`), describing sparsl as it ships plus the open work that `docs/limitations-and-known-issues.md` and `CHANGELOG.md` record. sparsl has no repo-local principles document beyond `AGENTS.md`, so no repo-local constitution exists; each `plan.md` judges the spec against the applicable articles of DevCouncil's `constitution.md` and marks the rest N/A.

## Active Specifications

| ID | Title | Scope | State | Entry |
|---|---|---|---|---|
| `001` | Deterministic Sparse and Scan Kernels with Fail-Closed Backends | The honesty gate, validated sparse plans, determinism and tolerance contract, SpMV/transpose/SpMM/spike/narrow-weight/LIF operators, the affine scan, and the benchmark harness | Shipped for CPU and Metal; CUDA declared and unavailable; four documentation and evidence tasks open | [`001-sparse-scan-kernels/spec.md`](001-sparse-scan-kernels/spec.md) |

## Validation

The gate is `devcouncil spec validate --all --strict`, run from the repository root (the command takes no `--project-root .`; a relative root is rejected). sparsl has no Makefile or justfile, so it is wired into the existing local gate `scripts/ci_local.sh` as the `==> specs` step (equivalent of a `check-specs` target). It needs the `devcouncil` binary on `PATH` and fails loudly without it; it is not run in GitHub Actions, whose runners do not have the binary. If your `devcouncil` predates `--all`, validate each spec instead:

```bash
devcouncil spec validate 001-sparse-scan-kernels --strict --json --project-root /Users/bharath/Code/research/sparsl
```
