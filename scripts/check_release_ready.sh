#!/usr/bin/env bash
# Fail closed before tag / cargo publish / GitHub Release.
# Catches version triad drift, dirty trees, and oversized/stale package contents.
# Portable: uses python3 + grep/sed only (no ripgrep) so GitHub runners work.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

release_mode=0
if [[ "${1:-}" == "--release" || "${GITHUB_REF_TYPE:-}" == "tag" || "${SPARSL_RELEASE_TAG:-0}" == "1" ]]; then
  release_mode=1
fi

crate="$(sed -n 's/^name = "\(.*\)"/\1/p' Cargo.toml | head -1)"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
if [[ -z "$crate" || -z "$version" ]]; then
  echo "error: could not parse name/version from Cargo.toml" >&2
  exit 1
fi

is_dev=0
if [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+-dev$ ]]; then
  is_dev=1
  if [[ "$release_mode" -eq 1 ]]; then
    echo "error: release tag cannot use pre-release version '$version'" >&2
    exit 1
  fi
elif ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "error: Cargo.toml version '$version' is neither x.y.z nor x.y.z-dev" >&2
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "error: working tree is dirty; commit or stash before release" >&2
  git status --porcelain >&2
  exit 1
fi

version_ok() {
  local found="$1"
  local expected="$2"
  if [[ "$found" == "$expected" ]]; then
    return 0
  fi
  if [[ "$is_dev" -eq 1 && "$found" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    local base="${expected%-dev}"
    if python3 - "$found" "$base" <<'PY'
import sys
a = tuple(int(x) for x in sys.argv[1].split("."))
b = tuple(int(x) for x in sys.argv[2].split("."))
sys.exit(0 if a <= b else 1)
PY
    then
      return 0
    fi
  fi
  return 1
}

readme_ver="$(
  python3 - <<'PY'
import pathlib, re, sys
text = pathlib.Path("README.md").read_text()
m = re.search(r"\*\*Status\*\* \| \[`([0-9]+\.[0-9]+\.[0-9]+(?:-dev)?)`\]", text)
sys.stdout.write(m.group(1) if m else "")
PY
)"
if ! version_ok "$readme_ver" "$version"; then
  echo "error: README Status is '${readme_ver:-<missing>}' but Cargo.toml is '$version'" >&2
  exit 1
fi

changelog_ver="$(
  python3 - <<'PY'
import pathlib, re, sys
text = pathlib.Path("CHANGELOG.md").read_text()
m = re.search(r"^## \[([0-9]+\.[0-9]+\.[0-9]+(?:-dev)?)\]", text, re.M)
sys.stdout.write(m.group(1) if m else "")
PY
)"
if ! version_ok "$changelog_ver" "$version"; then
  echo "error: newest CHANGELOG version is '${changelog_ver:-<missing>}' but Cargo.toml is '$version'" >&2
  exit 1
fi

footer_ver="$version"
if [[ "$is_dev" -eq 1 ]]; then
  footer_ver="$changelog_ver"
fi
if ! grep -q "^\[${footer_ver}\]:" CHANGELOG.md; then
  echo "error: CHANGELOG.md missing footer link [$footer_ver]:" >&2
  exit 1
fi

# A `-dev` version on main is between releases, so [Unreleased] is expected to
# carry entries; release mode already rejects `-dev`, so the gate below still
# runs for every version that can be tagged.
if [[ "$is_dev" -eq 0 ]]; then
python3 - <<'PY'
import pathlib, re, sys
text = pathlib.Path("CHANGELOG.md").read_text(encoding="utf-8")
m = re.search(r"^## \[Unreleased\]\s*\n(.*?)(?=^## \[|\Z)", text, re.M | re.S)
if m:
    body = m.group(1)
    # Before cutting a release, [Unreleased] must not carry leftover bullet entries
    # (move them into the new version heading first).
    bullets = [line.strip() for line in body.splitlines() if re.match(r"^\s*[-*]\s+\S", line)]
    if bullets:
        print(
            f"error: CHANGELOG.md [Unreleased] still has {len(bullets)} unmoved entry bullet(s); "
            "move them under the release heading before tagging",
            file=sys.stderr,
        )
        sys.exit(1)
PY
fi

if [[ -f Cargo.lock ]]; then
  lock_ver="$(
    CRATE="$crate" python3 - <<'PY'
import os, pathlib, re, sys
text = pathlib.Path("Cargo.lock").read_text()
crate = os.environ["CRATE"]
m = re.search(rf'^name = "{re.escape(crate)}"\nversion = "([^"]+)"', text, re.M)
sys.stdout.write(m.group(1) if m else "")
PY
  )"
  if [[ -n "$lock_ver" && "$lock_ver" != "$version" ]]; then
    echo "error: Cargo.lock has $crate $lock_ver but Cargo.toml is $version" >&2
    exit 1
  fi
fi

echo "==> cargo package --locked --list ($crate $version)"
cargo package --locked --list >"/tmp/${crate}-package.list"
if grep -E '\.devmap/|@2048\.png|build_logo\.py|assets/concepts/' "/tmp/${crate}-package.list"; then
  echo "error: package list contains excluded/stale paths (listed above)" >&2
  exit 1
fi

echo "==> cargo package --locked (verify build)"
cargo package --locked >/tmp/"${crate}-package.log" 2>&1

if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "==> DOCS_RS=1 cargo check (docs.rs AOT skip)"
  DOCS_RS=1 cargo check --locked >/tmp/"${crate}-docsrs.log" 2>&1 || {
    echo "error: DOCS_RS=1 cargo check failed; see /tmp/${crate}-docsrs.log" >&2
    exit 1
  }
fi

echo "release-ready: $crate $version"
