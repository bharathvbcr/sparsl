#!/usr/bin/env python3
"""Synchronize and verify source-generated doc sections in sparsl.

Usage:
    python3 scripts/sync_docs.py          # regenerate marker blocks in place
    python3 scripts/sync_docs.py --check  # fail if any generated block or doc check drifts
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

UNIMPLEMENTED_CLAIM_PATTERNS = (
    (r"\bst[-_]gate\b", "unimplemented `st-gate` claim"),
    (r"\bgradient masks?\b", "unimplemented sparse gradient mask claim"),
    (r"\brecompute maps?\b", "unimplemented dynamic sparse recompute map claim"),
    (r"(?:outperform|against|vs\.?)\s+dense GEMMs?", "unimplemented dense GEMM comparison claim"),
)


def parse_module_map_from_lib_rs() -> list[tuple[str, str]]:
    text = (ROOT / "src/lib.rs").read_text(encoding="utf-8")
    in_map = False
    rows: list[tuple[str, str]] = []
    for line in text.splitlines():
        if line.strip() == "//! # Module map":
            in_map = True
            continue
        if in_map:
            if line.startswith("//! # "):
                break
            m = re.match(r"^//!\s*\|\s*\[`([^`]+)`\]\s*\|\s*(.+?)\s*\|\s*$", line)
            if m:
                mod_name = m.group(1)
                summary = re.sub(r"\[`([^`]+)`\]", r"`\1`", m.group(2))
                rows.append((mod_name, summary))
    if not rows:
        raise RuntimeError("Could not parse `# Module map` table from src/lib.rs")
    return rows


def list_checked_in_examples() -> list[str]:
    examples_dir = ROOT / "examples"
    names = sorted(p.stem for p in examples_dir.glob("*.rs") if p.is_file())
    if not names:
        raise RuntimeError("Could not find any checked-in examples in examples/*.rs")
    return names


def render_module_map(rows: list[tuple[str, str]]) -> str:
    lines = [
        "| Module | Summary (from `src/lib.rs`, build full docs with `cargo doc --no-deps`) |",
        "| --- | --- |",
    ]
    for mod_name, summary in rows:
        lines.append(f"| `{mod_name}` | {summary} |")
    return "\n".join(lines)


def render_examples_list(names: list[str]) -> str:
    joined = ", ".join(f"`{name}`" for name in names)
    return f"Checked-in examples (`examples/*.rs`): {joined}."


def replace_marker(text: str, marker: str, body: str, path: Path) -> str:
    begin = f"<!-- BEGIN GENERATED: {marker} -->"
    end = f"<!-- END GENERATED: {marker} -->"
    pattern = re.compile(
        re.escape(begin) + r"\n.*?\n" + re.escape(end),
        re.DOTALL,
    )
    if not pattern.search(text):
        raise RuntimeError(f"Missing marker {marker!r} in {path.relative_to(ROOT)}")
    replacement = f"{begin}\n{body}\n{end}"
    return pattern.sub(lambda _: replacement, text, count=1)


def check_no_unimplemented_claims(errors: list[str]) -> None:
    for rel in ("README.md", "AGENTS.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for pat, desc in UNIMPLEMENTED_CLAIM_PATTERNS:
            if re.search(pat, text, re.IGNORECASE):
                errors.append(f"{rel} contains {desc} (matched `{pat}`)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated doc sections and doc invariants without modifying files.",
    )
    args = parser.parse_args()

    module_rows = parse_module_map_from_lib_rs()
    example_names = list_checked_in_examples()

    readme = ROOT / "README.md"
    original = readme.read_text(encoding="utf-8")
    updated = replace_marker(original, "module-map", render_module_map(module_rows), readme)
    updated = replace_marker(updated, "examples-list", render_examples_list(example_names), readme)

    errors: list[str] = []
    if updated != original:
        if args.check:
            errors.append("README.md is out of date with src/lib.rs / examples/; run `python3 scripts/sync_docs.py`")
        else:
            readme.write_text(updated, encoding="utf-8")
            print("updated: README.md")
    elif not args.check:
        print("docs already up to date")

    if args.check:
        check_no_unimplemented_claims(errors)

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.check:
        print("docs sync ok: module map, checked-in examples, and capability claims verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
