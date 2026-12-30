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


def test_r10_1_ofn_sio_aro_bridges_match_prose_and_supplement() -> None:
    """R10.1: Verify exact SIO--ARO bridge axioms in nelly-amr-sio-mechanistic.ofn against aro.owl.gz, sio-release.owl.gz, and Note S1."""
    import re
    ofn = (REPO_ROOT / "ontology/nelly-amr-sio-mechanistic.ofn").read_text(encoding="utf-8")
    bridges = re.findall(r"SubClassOf\(obo:(ARO_\d+)\s+sio:(SIO_\d+)\)", ofn)
    expected = [
        ("ARO_1000003", "SIO_010038"),
        ("ARO_3000000", "SIO_010046"),
        ("ARO_3000557", "SIO_010343"),
        ("ARO_3009640", "SIO_010043"),
        ("ARO_3000708", "SIO_010046"),
        ("ARO_1000002", "SIO_000006"),
        ("ARO_0010000", "SIO_010284"),
        ("ARO_0001004", "SIO_010036"),
    ]
    assert bridges == expected, f"SIO--ARO bridge mismatch in .ofn: {bridges}"
    # If paper/supplement.tex is present, ensure Note S1 lists every exact bridge and never maps ARO_3000557->SIO_010038 or ARO_3000244 to antibiotic target
    sup_p = REPO_ROOT / "paper/supplement.tex"
    if sup_p.is_file():
        sup_txt = sup_p.read_text(encoding="utf-8")
        for aro, sio in expected:
            a_tex = aro.replace("_", "\\_")
            s_tex = sio.replace("_", "\\_")
            assert re.search(
                rf"\\texttt\{{{re.escape(a_tex)}\}}[^,;\n]*\$\\to\$\s*\\texttt\{{{re.escape(s_tex)}\}}",
                sup_txt,
            ), f"Missing exact bridge {aro}->{sio} in supplement.tex"
        assert "ARO\\_3000244} antibiotic target" not in sup_txt
        assert "reduced permeability to antibiotic" in sup_txt
