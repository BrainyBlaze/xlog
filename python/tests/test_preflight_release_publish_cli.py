from __future__ import annotations

import json
import subprocess


def test_preflight_release_publish_help() -> None:
    proc = subprocess.run(
        ["bash", "scripts/preflight_release_publish.sh", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "usage: scripts/preflight_release_publish.sh" in proc.stdout
    assert "--dry-run" in proc.stdout


def test_preflight_release_publish_dry_run() -> None:
    proc = subprocess.run(
        ["bash", "scripts/preflight_release_publish.sh", "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "python3 scripts/validate_package_metadata.py" in proc.stdout
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version=1"],
        text=True,
    )
    expected = sorted(
        p["name"]
        for p in json.loads(metadata)["packages"]
        if p["publish"] is None or "crates-io" in p["publish"]
    )
    prefix = "+ cargo package --locked --allow-dirty --no-verify --list -p "
    planned = sorted(
        line[len(prefix) :] for line in proc.stdout.splitlines() if line.startswith(prefix)
    )
    assert planned == expected
    assert {"xlog-cpu", "xlog-provenance", "xlog-cli", "xlog-cuda"} <= set(planned)
    assert "pyxlog" not in planned
    assert "Dry run complete." in proc.stdout
