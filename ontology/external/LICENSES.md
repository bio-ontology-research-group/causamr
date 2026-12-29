# External Ontology Snapshots and Attribution

This directory ships compressed copies of the exact upstream ontology snapshots hashed in
`results/r5_owl_compiler_audit.json` so that offline ROBOT/ELK/HermiT verification and pure-OWL
compilation replay end-to-end from the public release archive without external downloads.

1. **`sio-release.owl.gz`** — Semanticscience Integrated Ontology (SIO) v1.64 (`modified: 2026-12-23`).
   - Version IRI: `http://semanticscience.org/ontology/sio/v1.64/sio-release.owl`
   - Upstream repository: `https://github.com/MaastrichtU-IDS/semanticscience`
   - License: **CC BY 4.0** (Creative Commons Attribution 4.0 International)
   - Citation: Dumontier M et al., *Journal of Biomedical Semantics* 2014;5:14.
   - Decompressed SHA-256: `b06eed118ff809099c1e3772f6b83958264d031a496619f62bf0b0b0b9f6ffce`

2. **`aro.owl.gz`** — Antibiotic Resistance Ontology (ARO) from the Comprehensive Antibiotic Resistance Database (CARD), OBO date `12:08:2026 11:14` (upstream header `versionIRI` is null).
   - Ontology IRI: `http://purl.obolibrary.org/obo/antibiotic_resistance.owl`
   - Upstream distribution: `https://card.mcmaster.ca/download`
   - License: **CC BY 4.0** (Creative Commons Attribution 4.0 International)
   - Citation: Alcock BP et al., *Nucleic Acids Research* 2023;51(D1):D690–D699.
   - Decompressed SHA-256: `0207b9156898d011cff6397a1cf5b0e178ce7806222c73de875b57a0d0e6b6fc`
