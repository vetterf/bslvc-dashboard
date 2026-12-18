import sqlite3

from pages.data.database_versions import discover_database_versions
from pages.data.select_options import ordered_select_options


def _write_database(path, version):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE DatabaseMetadata (Version TEXT)")
        db.execute("INSERT INTO DatabaseMetadata (Version) VALUES (?)", (version,))


def test_database_selector_marks_default_and_sorts_snapshots(tmp_path):
    latest = tmp_path / "BSLVC_sqlite.db"
    _write_database(latest, "20261208")
    _write_database(tmp_path / "BSLVC_sqlite_v.1.2.db", "20260616")
    _write_database(tmp_path / "BSLVC_sqlite_v.1.0.db", "20260512")

    versions = discover_database_versions(latest)

    assert [version.key for version in versions] == ["latest", "v.1.0", "v.1.2"]
    assert versions[0].label == "BSLVC v.1.4 (20261208) (default)"
    assert [version.label for version in versions[1:]] == [
        "BSLVC v.1.0 (20260512)",
        "BSLVC v.1.2 (20260616)",
    ]


def test_dropdown_options_mark_default_and_sort_rest():
    options = [
        {"value": "z", "label": "Zulu"},
        {"value": "a", "label": "Alpha"},
        {"value": "default", "label": "Middle"},
    ]

    assert ordered_select_options(options, "default") == [
        {"value": "default", "label": "Middle (default)"},
        {"value": "a", "label": "Alpha"},
        {"value": "z", "label": "Zulu"},
    ]
