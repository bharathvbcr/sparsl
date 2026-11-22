# sparsl documentation

_Read at sparsl 27f0500 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

sparsl is the sparse computing extension of ojas: deterministic CSR/CSC sparse products, leaky integrate-and-fire updates, bitpacked spikes and an affine prefix scan, with CPU and Metal backends that cannot misreport where work ran. These pages are for developers, ML and infra engineers, and AI coding agents.

| Page | Read it for |
|---|---|
| [developer-guide.md](developer-guide.md) | Why the crate exists, its two core properties, getting started, a feature tour with source entry points, the specifications (determinism scope, tolerance functions, validation, unsafe surface, MSRV), testing, and an agent section with invariants and pitfalls |
| [limitations-and-known-issues.md](limitations-and-known-issues.md) | CUDA, the Metal-only GPU, tolerance instead of bit equality, f16 as raw bits, where the GPU loses, and open items with dated sources |

Other entry points:

| Resource | What it is |
|---|---|
| [../README.md](../README.md) | Overview, usage, historical performance tables, testing summary. Some of its claims are stale; the developer guide lists the drift. |
| [../AGENTS.md](../AGENTS.md) | The invariants a change must keep. Short and checked against the code on 2026-11-22. |
| [../CHANGELOG.md](../CHANGELOG.md) | Release history. [Unreleased] is behind the code; see the limitations page. |
| [docs.rs/sparsl](https://docs.rs/sparsl) | Generated API documentation, built with `--features metal`, default target `aarch64-apple-darwin`, also `x86_64-unknown-linux-gnu` (`Cargo.toml:30-35`). Treat the published version as the last release (0.3.0), not this checkout (inferred; crates.io was not queried). |
| `../scripts/ci_local.sh` | Local mirror of the CI gates |
| `../examples/readme.rs` | The README program, built on every check |

## Conventions on these pages

- `path:line` citations are relative to the sparsl repository root.
- Benchmark numbers are linked or quoted with their source. The README's tables are historical and have no checked-in logs; re-run the `*_crossover` examples before relying on one.
- Where a doc and the code disagree, the code wins, and the page ends with a "Doc drift noticed" table.
