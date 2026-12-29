"""Verify bundled external ontology snapshots (CC-BY-4.0) and host helper scripts (R5c.14)."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_gzip_decompressed(gz_path: Path) -> str:
    h = hashlib.sha256()
    with gzip.open(gz_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_bundled_external_ontologies_match_owl_audit_sha256() -> None:
    ext_dir = REPO_ROOT / "ontology/external"
    sio_gz = ext_dir / "sio-release.owl.gz"
    aro_gz = ext_dir / "aro.owl.gz"
    licenses = ext_dir / "LICENSES.md"

    assert sio_gz.is_file(), "Missing bundled SIO release snapshot"
    assert aro_gz.is_file(), "Missing bundled ARO snapshot"
    assert licenses.is_file(), "Missing ontology/external/LICENSES.md"

    audit = json.loads((REPO_ROOT / "results/r5_owl_compiler_audit.json").read_text())
    expected_sio = audit["pinned_inputs"]["sio_owl"]["sha256"]
    expected_aro = audit["pinned_inputs"]["aro_owl"]["sha256"]

    assert _sha256_gzip_decompressed(sio_gz) == expected_sio
    assert _sha256_gzip_decompressed(aro_gz) == expected_aro

    lic_txt = licenses.read_text()
    assert expected_sio in lic_txt
    assert expected_aro in lic_txt
    assert "CC BY 4.0" in lic_txt


def test_saudi_clinical_callers_helper_bundled_and_parseable() -> None:
    helper = REPO_ROOT / "scripts/predict_saudi_clinical_callers.py"
    assert helper.is_file(), "Missing bundled scripts/predict_saudi_clinical_callers.py"
    src = helper.read_text(encoding="utf-8")
    compile(src, str(helper), "exec")
    assert len(src) > 1000
