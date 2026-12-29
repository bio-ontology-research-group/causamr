# CausAMR

**Predicting drug resistance with an ontology-grounded causal knowledge graph**

CausAMR separates biological semantics from statistical fitting across eight cohorts (*Staphylococcus aureus* public, primary clinical external Saudi `PRJEB59751`, and five-study external BV-BRC united into a six-study transportability cohort; *Mycobacterium tuberculosis*; *Pseudomonas aeruginosa* CV and pre-registered external `pa-ext-lock-v1`; KG-only HIV-1; and a *Saccharomyces cerevisiae* high-growth control). Release **v1.4.4** includes:
1. **Primary clinical external validation on Saudi *S. aureus* (`PRJEB59751`, $n=582$, 29 clusters) + unified six-study, four-continent external *S. aureus* cohort ($n=1{,}894$ QC, 49 joint Mash clusters, 31 spanning studies):** exact joint clustering (`eval_archive/sa_6study_joint_clusters.json.gz`, plus offline cross-cohort $\le 0.005$ edge list `results/saudi_to_blinded_le005_edges.tsv.gz`), matched public-1,750 `v8_mechanistic_no_kg_cal` on Saudi (`eval_archive/sa_saudi_eval.json.gz`, `results/r6_saudi_v8_no_kg_cal.json.gz`), unified $2\times 3$ shared-cluster transportability matrix with fixed-study-set equal-6 sensitivity (`12,745/20,000` draws retaining all six studies), pooled CORP/PAV decomposition, distant-lineage (`Mash >= 0.005`, $n=199$) and direct-binary sensitivities, and separate five-study post-v9 sensitivity stratum (`scripts/r5_transportability_and_corp.py`);
2. **Binary 2026 WHO v3.0 calling across all 38,422 CRyPTIC *M. tuberculosis* isolates verified directly against unmodified official `TB-Profiler v7.0.1` (`scripts/run_r6_tb_whov3_exact_vcf.py`, `results/r7_tbprofiler_v7_official_audit.json`, `eval_archive/tb_tbp7_552_official_calls.json.gz`):** `who_v3` `mutations.json` + `rules.yml` scored from raw minos VCFs (100.0% coverage across 277,208 graded tests coding Group 3 uncertain variants as S, paired with Group-3 abstention and WHO v2.0-called sensitivities), directly audited against official `TB-Profiler v7.0.1` (`quay.io/biocontainers/tb-profiler:7.0.1--pyhdfd78af_0`, byte-identical database files) across 500 stratified CRyPTIC isolates (`4,734/4,735` = `99.98%` exact two-state agreement, reproducible offline from the two archives via embedded `idx_of_sid`) and all 52 held-out *Rv0678*--*mmpL5/S5* double-mutants (`0/32` BDQ FP and `1/33` CFZ FP on an *mmpS5* LoF carrier because `rules.yml` omits obligate subunit *mmpS5*);
3. **Pre-registered external *P. aeruginosa* cohort ($n=405$ QC, 143 Mash clusters, 0 CV identifier overlap; 321/405 $\text{Mash}\le 0.005$ and 84/405 $>0.005$ to CV-1387, 0 exact-zero duplicates; `eval_archive/pa_external_eval.json.gz`, `eval_archive/pa_external_predictions_locked.json.gz`):** protocol (`results/pa_external_preregistered_protocol.json`: 11 core primary drugs [3,659 tests], 13 secondary drugs [4,457 tests], primary full vs Null KG, four-way Holm--Bonferroni secondary family at $\alpha=0.05$, clinical thresholds `[0.3, 0.5, 0.7]`, CORP/PAV) and 13 frozen arms tagged at `pa-ext-lock-v1`; the retrieval script checked the public tag before submitting its BV-BRC request, recording Git commit date (`2026-12-29T10:04:59Z`) and local UTC request time (`2026-12-29T10:05:17Z`; 4,457 direct-binary observations, 0 MIC conversions; shift diagnosis in `results/r6_pa_external_shift_diagnosis.json`);
4. **Self-contained offline ontology & caller bundling (`ontology/external/`, `scripts/predict_saudi_clinical_callers.py`):** bundles the exact CC BY 4.0 SIO v1.64 (`sio-release.owl.gz`), CARD ARO (`aro.owl.gz`), `LICENSES.md`, candidate metadata (`scripts/r6_pa_external/pa_external_candidates_meta.json`), and clinical caller helper module with SHA-256 bit-identity tests (`tests/test_external_ontologies_and_scripts.py`), alongside external-protocol and macro-verifier regression tests (`tests/test_r6_round6_validations.py`, `tests/test_archive_schema_and_semantics.py`);
5. **Standalone pure-OWL compiler, bundled ELK closure, & proof ledger (`causamr/owl_circuit_compiler.py`, `ontology/robot_reports/elk_subclass_pairs.tsv.gz`, `results/r5_owl_proof_ledger.json`):** IRI-bound collision-safe entity/pathogen naming (`Gene_<pk>_*`, `Complex_<pk>_*`) invariant to prefix removal, label deletion, and duplicate prefixed labels, 316/316 verified proof entries, canonical ARO-IRI and raw-spelling diffs, bit-exact inferred-vs-materialized circuit and float64 parity, 5/5 individual and combined rewrite checks, exact HermiT witness verification (`ProbeUnsatClass` in `ontology/robot_reports/robot_hermit_probeE.log`), and an offline saved-closure compiler audit (`scripts/run_r5_owl_proof_and_compiler_audit.py`).

## Semantics and Architecture

1. **Static KG builder vs standalone pure-OWL compiler (`causamr/build_sio_owl_kb.py`, `causamr/owl_circuit_compiler.py`, `ontology/`)**: Local entity classes (128 gene-prefixed product/determinant classes: 62 SIO protein `SIO_010043`, 30 SIO enzyme `SIO_010343`, 34 ARO, 2 local; zero direct SIO gene parents) and separate SIO biological-process classes are classified offline with ELK (pinned SIO v1.64 modified 2026-12-23, ARO OBO date 2026-08-12; merged ontology outside the OWL 2 EL profile) and checked with HermiT on the SIO STAR module (24 seed terms) plus local axioms (0 SPARQL `owl:Nothing` unsatisfiable classes on both ELK and HermiT; verbatim logs under `ontology/robot_reports/`). Independently, `causamr/owl_circuit_compiler.py` compiles `drugs`, `per_drug_roles`, `complexes`, and `chromosomal_inactivators` strictly from `.ofn` + ELK closure with a 316-entry checkable proof ledger (170 direct + 146 from Chains 1--4), exact canonical ARO-IRI equivalence across all 316/316 roles against shipped v9 circuits (including 38 roles under 3 PA slash-vs-underscore aliases), 5/5 rewrite invariance, and exact HermiT witness detection (`ProbeUnsatClass`).
2. **Differentiable biophysical circuit (`causamr/do_intervention.py`)**: Evaluates intracellular drug efficacy under genomic interventions $\mathrm{do}(V)$ in *S. aureus*, *M. tuberculosis*, and *P. aeruginosa*. Under any finite parameter vector $\theta \in \mathbb{R}^P$ and a fixed background event set, $\Delta_{\mathrm{do},d}(V)$ gives exact zero on wild type and unlinked variants, strictly increases under single repressor LoF on an unsaturated linked complex with intact subunits ($a_{\mathrm{pump}}(p) > 0$, $\eta_{\mathrm{mis},r} u_{\mathrm{mis},r} < 1$), and strictly decreases under single obligate-subunit LoF whenever $E_{\mathrm{expr}}(p) > 0$ and $a_{\mathrm{pump}}(p) > 0$ (directional checks also passed across 200 random parameter draws in `tests/test_archive_schema_and_semantics.py`). Includes an exact pure-NumPy float64 twin (`forward_do_circuit_numpy_fp64`).
3. **Mechanistic cross-attention predictor (`causamr/model.py`, `causamr/kg_prior.py`, `causamr/numpy_fp64.py`)**: Combines typed KG channels (optional 2-layer R-GCN), 4-head drug-conditioned cross-attention (head-averaged $\bar{\phi}_d$ and signed extreme $\phi^{\max}_d$), direct bypasses $s_{\mathrm{cur}}(\phi)$ and $r_{\mathrm{raw}}(V)$, and the biophysical circuit $\mathbf{z}_{\mathrm{do}} \in \mathbb{R}^6$ (positive slope on the direct skip $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ alongside unrestricted decoder weights $f_{\mathrm{dec}}$). Only *S. aureus* neural arms apply OOF temperature scaling; TB, PA, HIV-1, and yeast neural arms output raw `torch.sigmoid` probabilities.

## Supported Operations and Quick Verification

### Install (lightweight verification & pure-NumPy inference, no PyTorch required)

```bash
uv pip install -e ".[dev]"
```

For model training on CPU/GPU, install with the optional PyTorch extra:

```bash
uv pip install -e ".[train,dev]"
```

### 1. Run all six PyTorch-free unit test modules

```bash
uv run --extra dev pytest -q \
  tests/test_outer_evaluation.py \
  tests/test_causamr_circuit.py \
  tests/test_owl_compiler.py \
  tests/test_archive_schema_and_semantics.py \
  tests/test_external_ontologies_and_scripts.py \
  tests/test_r6_round6_validations.py
```

(`tests/test_mechanistic.py` exercises PyTorch model layers and requires the optional `train` extra.)

### 2. Independently verify all eight cohorts, 6-study transportability/CORP, WHO v3.0, pre-registered external PA, split guards, and LaTeX macros

```bash
uv run python3 scripts/verify_evaluation_archive.py \
  --out-json results/archive_verified_metrics.json
uv run python3 scripts/run_r5_owl_proof_and_compiler_audit.py \
  --out-dir /tmp/causamr_owl_audit
```

(Pass `--robot-jar /path/to/robot.jar` to `run_r5_owl_proof_and_compiler_audit.py` to re-run ROBOT/ELK/HermiT live directly from the bundled `ontology/external/*.owl.gz` snapshots; default offline mode replays directly from `ontology/robot_reports/elk_subclass_pairs.tsv.gz`.)

This script reads only local compressed per-isolate archives under `eval_archive/` (lossless IEEE-754 float64 for bacteria and HIV-1; six-decimal upstream probabilities for yeast neural arms), ground-truth labels, cluster assignments, non-empty outer-fold indices, split manifests, and pre-registration protocol files (zero external host paths). It fails with a non-zero exit code on any missing archive, empty/undersized partition, wrong fold count, cross-fold overlap, violated temporal order (`labels_retrieved_utc <= github_commit_utc`), missing protocol endpoint or locked model (checked before filtering), altered external cluster assignment, altered per-drug canonical `(gid, label)` SHA-256 hash, mismatched five-study locked-model crosswalk set, unequal paired scored ID set, parent-observation mismatch on TB all-52 holdout indices (35 measured cases under WHO v2.0 and WHO v3.0), undefined/unmapped used LaTeX macro, missing JSON file or field in the live source map, or numerical disagreement with `paper/numbers.tex`.

### 3. Rebuild all LaTeX macros, generated tables, publication figures, and manuscripts

```bash
uv run python3 scripts/build_fig1_architecture.py
uv run python3 scripts/build_numbers_and_figures.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
(cd paper && pdflatex supplement && pdflatex supplement)
```

## Exact Boundary Between Offline Score Replay and Upstream Reconstruction

- **Offline clean-checkout replay (zero external files, network access, or PyTorch required):** all six pure-NumPy test modules, bundled CC BY 4.0 SIO v1.64 (`ontology/external/sio-release.owl.gz`) and CARD ARO (`ontology/external/aro.owl.gz`) SHA-256 verification, independent pure-OWL compilation (`causamr/owl_circuit_compiler.py`), portable synthetic archive export (`causamr/archive_export.py`), 6-study joint Mash cluster replay from `results/saudi_to_blinded_le005_edges.tsv.gz`, offline 2-archive recomputation of the 500-isolate `TB-Profiler v7.0.1` concordance (`4,734/4,735`) and 52-isolate holdout parity (`65/65`) via embedded `idx_of_sid`, full eight-cohort archive + 6-study transportability + CORP/PAV + WHO v3.0 + pre-registered external PA verification (`scripts/verify_evaluation_archive.py`), all figure/table/macro rebuilds (`scripts/build_*.py`), and both PDF builds (`paper/main.pdf`, `paper/supplement.pdf`).
- **Upstream reconstruction (requires external host tools, raw genome assemblies, and/or network APIs):** re-running ROBOT v1.9.7+ / ELK / HermiT (`ontology/`, or `scripts/run_r5_owl_proof_and_compiler_audit.py --robot-jar ...`), re-calling raw assemblies with AMRFinderPlus 4.2.7, CARD RGI 6.0.8, ABRicate/ResFinder, minimap2, Mash, or official `TB-Profiler v7.0.1` (`quay.io/biocontainers/tb-profiler:7.0.1--pyhdfd78af_0`), re-querying live BV-BRC / Stanford Sierra APIs, and GPU/CPU PyTorch retraining from raw cohort feature packs (`scripts/run_r5_factorial_deduction_and_zeroshot.py`, `scripts/r6_pa_external/run_r6_pa_external_orix.py`; configurable via `CAUSAMR_CK_DIR` / `CAUSAMR_V6_DIR`).
- **Named summary-only sources outside per-isolate probability archives:** (i) ROBOT ELK/HermiT/SPARQL/profile logs, compiler audit, and 316-entry proof ledger (`ontology/robot_reports/`, `results/r4_owl_proof_audit.json`, `results/r5_owl_compiler_audit.json`, `results/r5_owl_proof_ledger.json`), (ii) PyTorch fixed-weight circuit swaps (`results/saudi_582_clean_interchange.json`, `results/faithfulness_interchange_results.json`) and TB 417-isolate full-input recomputation (`results/independent_audit_all5.json`), (iii) pure-NumPy vs PyTorch float64 parity checks, (iv) TB 16-drug L2 logistic, TB 16-drug macro zero-label summary, and Saudi training-prevalence baseline, (v) live Sierra returned-only validation and exploratory Rhee 2010 PI cutoff audit (`results/r5_sierra_hivdb98_validation.json`, `eval_archive/sierra_hivdb98_pattern_scores.json.gz`), (vi) pre-archive upstream AST reconciliation (`results/r3b_remediation_audit.json`, `results/r5_external_label_reconciliation.json`, `results/r6_pa_external_label_reconciliation.json`, `results/r6_tb_whov3_exact_audit.json`), (vii) official `TB-Profiler v7.0.1` 552-isolate concordance and holdout audit (`results/r7_tbprofiler_v7_official_audit.json`, `eval_archive/tb_tbp7_552_official_calls.json.gz`), and (viii) external *P. aeruginosa* shift diagnosis (`results/r6_pa_external_shift_diagnosis.json`).
- **Bundled inputs & upstream provenance:**
  - **SIO v1.64** (`ontology/external/sio-release.owl.gz`, CC BY 4.0, decompressed SHA-256 `b06eed118ff809099c1e3772f6b83958264d031a496619f62bf0b0b0b9f6ffce`): `http://semanticscience.org/ontology/sio/v1.64/sio-release.owl`.
  - **CARD ARO** (`ontology/external/aro.owl.gz`, CC BY 4.0, OBO date `12:08:2026 11:14`, decompressed SHA-256 `0207b9156898d011cff6397a1cf5b0e178ce7806222c73de875b57a0d0e6b6fc`; upstream header `versionIRI` is null): `https://card.mcmaster.ca/download`.
  - **Local mechanistic ontology** (`ontology/nelly-amr-sio-mechanistic.ofn`, SHA-256 `f0b032fda22a3cd6055632f4d9e0e5e02dae36678ca778f6fc1fcadf3d905f7c`): shipped directly in this repository.
  - **Clinical caller wrapper & candidate metadata:** `scripts/predict_saudi_clinical_callers.py` and `scripts/r6_pa_external/pa_external_candidates_meta.json` bundled directly in `scripts/`.
  - **Genomic & AST datasets:** BV-BRC (`https://www.bv-brc.org/`, BioProjects `PRJEB59751`, `PRJNA633996`, `PRJNA1050907`, `PRJEB24782`, `PRJNA819273`, `PRJDB16993`, PMID `35756053`), CRyPTIC v3.4.1 (`https://doi.org/10.5281/zenodo.15679730`), WHO TB `tbdb` `who_v3` (`https://github.com/jodyphelan/tbdb.git`, commit `52745ee7`, 2026-11-14; official `TB-Profiler v7.0.1` `who_v3` commit `618cf0ff`), Stanford HIVDB (`https://hivdb.stanford.edu/pages/geno-rx-datasets.html`, Sierra `HIVDB_9.8`), 1,002 Yeast (`http://1002genomes.u-strasbg.fr/`), and FungAMR (`https://github.com/Landrylab/FungAMR`).

## Scope and Limitations

- The biophysical circuit is implemented and evaluated in three bacterial pathogens (*S. aureus*, *M. tuberculosis*, and *P. aeruginosa*); HIV-1 and *S. cerevisiae* (high liquid growth control) evaluate the mechanistic KG without a circuit.
- The additive circuit skip $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ has a positive slope in $\Delta_{\mathrm{do},d}$, whereas the nonlinear decoder $f_{\mathrm{dec}}$ reads $\mathbf{z}_{\mathrm{do},d}$ through unrestricted weights.
- On the pre-registered external *P. aeruginosa* cohort (`pa-ext-lock-v1`; 321/405 $\text{Mash}\le 0.005$ and 84/405 $>0.005$ to CV-1387), the primary test favoured Null KG (`0.13270` vs `0.09580`), coinciding with a meropenem prevalence drop (`56.3%` to `29.1%`) and `PAO1_LOF:oprD` flags in `288/405` (`71.1%`) isolates whose observed carbapenem resistance rates matched unflagged isolates (single-reference calling error is one possible explanation), whereas adding the circuit lowered Brier over matched graph-only (`-0.00970`, $p_{\mathrm{Holm}}=0.0031$, clearing the `-0.002` panel margin) and four local binary rule implementations (the local ARDaP SQLite query failed on a missing `Var_type` column in `Variants_SNP_indel`, contributing zero ARDaP SNP/indel rules).
- Shared CRyPTIC--WHO v3.0 source overlap remains unmeasured, external *S. aureus* predictions were SHA-256-locked locally without a third-party timestamp, and external *P. aeruginosa* records the Git commit date and local UTC request time after verifying tag `pa-ext-lock-v1`.

## License and Citation

Code released under the MIT License (`LICENSE`); bundled upstream SIO and ARO snapshots under CC BY 4.0 (`ontology/external/LICENSES.md`). Machine-readable citation metadata are provided in `CITATION.cff` (v1.4.4).
