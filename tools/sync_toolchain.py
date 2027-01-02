#!/usr/bin/env python3
"""Sync or verify the pinned Blood toolchain version from workspace.blood.

workspace.blood is the single source of truth for the Blood toolchain version.
Run `--check` (default) to fail if docs or Modal scripts drifted from it, or
`--write` (optionally with `--linux-sha256 <hex>`) to update them in place.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / "workspace.blood"
SEMVER = r"\d+\.\d+\.\d+"

# Each entry maps a repo-relative path to (pattern, replacement_template) pairs.
# Observed historical notes (such as Windows Winsock import counts) are left
# out intentionally so bumping the toolchain never fabricates untested claims.
RULES: dict[str, list[tuple[str, str]]] = {
    "README.md": [
        (rf"\[Blood `{SEMVER}`\]", "[Blood `{v}`]"),
        (rf"badge/Blood-{SEMVER}-", "badge/Blood-{v}-"),
        (rf'alt="Blood {SEMVER}"', 'alt="Blood {v}"'),
        (rf"Install Blood {SEMVER},", "Install Blood {v},"),
    ],
    "site/PRODUCT.md": [
        (rf"written from scratch in Blood {SEMVER}", "written from scratch in Blood {v}"),
    ],
    "site/content/docs.md": [
        (rf"Install \[Blood {SEMVER}\]", "Install [Blood {v}]"),
    ],
    "site/content/download.md": [
        (rf"Install \[Blood {SEMVER}\]", "Install [Blood {v}]"),
    ],
    "bench/modal_cuda.py": [
        (rf'(?m)^BLOOD = "{SEMVER}"$', 'BLOOD = "{v}"'),
    ],
    "bench/modal_inkling.py": [
        (rf'(?m)^BLOOD = "{SEMVER}"$', 'BLOOD = "{v}"'),
    ],
}

SHA256_FILES = ("bench/modal_cuda.py", "bench/modal_inkling.py")


def read_workspace_version() -> str:
    text = WORKSPACE.read_text(encoding="utf-8")
    m = re.search(rf'toolchain:\s*"({SEMVER})"', text)
    if not m:
        raise SystemExit(f"error: could not find toolchain version in {WORKSPACE}")
    return m.group(1)


def apply_rules(rel: str, text: str, version: str, linux_sha256: str | None) -> str:
    updated = text
    for pattern, template in RULES[rel]:
        new_text, count = re.subn(pattern, template.format(v=version), updated)
        if count == 0:
            raise SystemExit(f"error: pattern {pattern!r} matched nothing in {rel}")
        updated = new_text
    if linux_sha256 and rel in SHA256_FILES:
        new_text, count = re.subn(
            r'(?m)^BLOOD_SHA256 = "[0-9a-f]{64}"$',
            f'BLOOD_SHA256 = "{linux_sha256}"',
            updated,
        )
        if count == 0:
            raise SystemExit(f"error: BLOOD_SHA256 matched nothing in {rel}")
        updated = new_text
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify all files match workspace.blood (default)")
    mode.add_argument("--write", action="store_true", help="update files to match workspace.blood")
    parser.add_argument(
        "--linux-sha256",
        help="64-hex SHA-256 of blood-<version>-linux-x86_64.tar.gz for bench/modal_*.py",
    )
    args = parser.parse_args()

    if args.linux_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.linux_sha256):
        raise SystemExit("error: --linux-sha256 must be 64 lowercase hex characters")

    version = read_workspace_version()
    stale: list[str] = []

    for rel in RULES:
        path = ROOT / rel
        original = path.read_text(encoding="utf-8")
        expected = apply_rules(rel, original, version, args.linux_sha256)
        if expected != original:
            if args.write:
                path.write_text(expected, encoding="utf-8")
                print(f"updated {rel} -> {version}")
            else:
                stale.append(rel)

    if args.write:
        if not stale:
            print(f"ok: all managed files synced to Blood {version}")
        return 0

    if stale:
        print(f"error: toolchain version mismatch against workspace.blood ({version}):", file=sys.stderr)
        for rel in stale:
            print(f"  - {rel}", file=sys.stderr)
        print("run: python3 tools/sync_toolchain.py --write", file=sys.stderr)
        return 1

    print(f"ok: all {len(RULES)} managed files match workspace.blood ({version})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
