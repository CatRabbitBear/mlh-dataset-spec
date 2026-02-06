from __future__ import annotations

from pathlib import Path

from mlh_data.io.json_files import (
    load_manifest,
    load_roles,
    load_schema,
    load_split_specs,
    load_stats,
)


def test_missing_metadata_files_only_warn(tmp_path: Path) -> None:
    folder = tmp_path / "empty_artifact"
    folder.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []

    manifest, warnings = load_manifest(folder, warnings)
    schema, warnings = load_schema(folder, warnings)
    roles, warnings = load_roles(folder, warnings)
    stats, warnings = load_stats(folder, warnings)
    splits, warnings = load_split_specs(folder, warnings)

    assert manifest is None
    assert schema is None
    assert roles is None
    assert stats is None
    assert splits == {}

    # We should have warnings, but no exceptions occurred
    assert any("missing manifest.json" in w for w in warnings)
    assert any("missing schema.json" in w for w in warnings)
    assert any("missing roles.json" in w for w in warnings)
    assert any("missing stats.json" in w for w in warnings)
    assert any("missing splits/ directory" in w for w in warnings)
