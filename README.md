# CausAMR

**Predicting drug resistance with an ontology-grounded causal knowledge graph**

CausAMR separates formal biological semantics from statistical fitting across three primary bacterial pathogens (*Staphylococcus aureus*, *Mycobacterium tuberculosis*, and *Pseudomonas aeruginosa*; 44,682 archived bacterial entries [44,768 QC] across six cohorts, plus cross-kingdom KG-only controls on HIV-1 and *Saccharomyces cerevisiae*). Release **v1.7.3** bundles ten gzipped bacterial data files under `data/` (all seven bacterial derived training and external feature packs plus all three canonical audited mechanistic KG JSONs, total 18.68 MB, verified by `data/MANIFEST.sha256.json`), the upstream CC BY 4.0 SIO/ARO ontologies, complete OWL 2 DL (`km`) and ROBOT ELK/HermiT audit artifacts and runner scripts, and lossless evaluation archives:

1. **Full OWL 2 DL (`km`) and ROBOT/ELK audited 312-role SIO--ARO ontology, pure-OWL compiler, scaling audit, and proof ledger (`causamr/build_sio_owl_kb.py`, `causamr/owl_circuit_compiler.py`, `scripts/run_r12_km_owl2dl_audit.py`, `scripts/evaluate_owl_compiler_scaling.py`, `ontology/robot_reports/`, `results/r12_km_owl2dl_audit.json`, `results/r5_owl_proof_ledger.json`, `results/r12_owl_compiler_method_eval.json`):** eight SIO--ARO subclass bridge assumptions were adopted after auditing definitions in bundled `ontology/external/{sio-release,aro}.owl.gz` (5 overbroad bridges excluded; local molecular expression-regulation properties under `SIO_000294`; multi-chain pumps typed `SIO_010497`, single-chain pumps `SIO_010043`). Full OWL 2 DL reasoning with `km` over the merged SIO v1.64 + ARO + local ontology (`19,773` logical axioms in $\mathcal{SRIQ}(\mathcal{D})$, `0` dropped) confirms consistency, `0` unsatisfiable classes, `185,748` entailed subclass pairs, exact `ProbeUnsatClass` witness detection, and bit-identical compiled circuit outputs across all `312/312` proof-ledger entries (`165` direct one-step assertions and `147` distinct chain-inferred roles from Chains 1--6) relative to offline ROBOT v1.9.7 ELK and scoped HermiT (`0` unsat).
2. **Coordinatewise monotone drug-local circuit fusion with verified float64 NumPy parity (`causamr/model.py`, `causamr/numpy_fp64.py`, `results/r12_monotone_fp64_parity.json`, `tests/test_causamr_circuit.py`):** `CausAMR-Monotone` (`monotone_circuit_readout=True`) excludes all six circuit channels $\mathbf{z}_{\mathrm{do},d}$ from the nonlinear multilayer perceptron $f_{\mathrm{dec}}$ and routes them exclusively through strictly positive per-drug $\mathrm{softplus}$ weights outside $f_{\mathrm{dec}}$, guaranteeing coordinatewise circuit-channel monotonicity in real arithmetic ($\partial z_d / \partial z_{\mathrm{do},d,k} > 0$) and bit-for-bit zero cross-drug bleed ($\partial z_{d'} / \partial \mathbf{z}_{\mathrm{do},d} = \mathbf{0}$ for $d' \neq d$, verified with `np.array_equal` in `tests/test_causamr_circuit.py`). Direct PyTorch-versus-NumPy float64 export parity on a trained `CausAMR-Monotone` model (`results/r12_monotone_fp64_parity.json`) matches within `4.40e-10` (probability) across all 582 Saudi isolates and `1.49e-09` across all 1,312 external five-study isolates.
3. **Canonical-audited external *S. aureus* reanalysis, keyed leave-determinant-out transfer, and low-label scaling (`eval_archive/r12_sa_audited_eval.json.gz`, `scripts/run_r12_sa_decisive_orix.py`):** evaluates `CausAMR-Monotone`, matched `Graph-only`, 10 audited 5-seed circuit-free shuffles (±curated), symbol-normalized `Null KG`, filtered `CARD RGI`, and calibrated `L2-LR`/`RF`/`HistGBT` on the canonical 312-role ontology across five external BV-BRC studies (`n=1,287` exploratory 4D / `n=1,296` 13D), clinical Saudi `PRJEB59751` (`n=582`, 11D), and retrospective public cohorts (`2,505` scored 11D / `2,559` scored 12D of `2,574` QC), plus keyed per-isolate zero-label ($N=0$) ELK/Direct rankings, keyed per-isolate leave-determinant-out evaluations across all 10 drug--cohort cells (`ermB`, `fus` family, `tetL`, `lnu/lsa`), and low-label learning curve summaries (`N=50`--1,750).
4. **Phenotype-blind zero-shot multi-subunit epistasis and direct-preserving OWL-chain isolation in *M. tuberculosis* (`eval_archive/r12_tb_decisive_eval.json.gz`, `scripts/run_r12_tb_decisive_orix.py`, `eval_archive/tb_tbp7_552_official_calls.json.gz`):** withholds all 505 *mmpL5*/*mmpS5* LoF isolates from every training fold and scores all 885 held-out bedaquiline locus variants (disjoint strata: 613 solo *Rv0678*, 32 susceptible double mutants, 240 solo subunit LoFs) and 12,015 CRyPTIC tests across 9 matched arms (including ledger-exact direct-preserving `Asserted-only NC` retaining 37/37 direct TB roles), alongside canonical 16D/15D monotone CV (`0.04149` / `0.04120`, matched 20,000-draw paired contrasts vs 2026 WHO v3.0 binary and OOF frequency-recalibrated calls, verified against official `TB-Profiler v7.0.1`), keyed 16D zero-label ($N=0$) ELK/Direct rankings, and Fold-0 learning curve summaries (`N=250`--5,000).
5. **Retrospective 38-locus exact-ORF *P. aeruginosa* reanalysis at matched batch size 64 alongside preserved `pa-ext-lock-v1` (`eval_archive/r12_pa_v2_eval.json.gz`, `results/pa_38loci_v2_audit.json`, `scripts/rebuild_pa_38loci_v2.py`, `scripts/run_r12_pa_clean38_orix.py`):** preserves the publicly tagged `pa-ext-lock-v1` locked archives with **0-line diff** while providing exact-ORF calling across all 38 PAO1 loci, evaluated uniformly at batch size 64 (raw and CV-OOF temperature-scaled for all neural and tabular arms) across CV-1387, External-405, 5 circuit-free shuffled seeds, ledger-exact direct-preserving `Asserted-only NC` (50/50 direct PA roles retained), keyed zero-label ($N=0$) ELK/Direct rankings, local hybrid rules (AMRFinderPlus + ARDaP SQLite), and low-label learning curve summaries (`N=100`--1,387).
6. **Bundled bacterial packs, canonical audited KGs, and verified score replay (`data/MANIFEST.sha256.json`, `scripts/build_r12_archives_and_verify.py`, `scripts/verify_evaluation_archive.py`):** bundles all seven gzipped bacterial feature packs plus all three canonical audited KG JSONs (`18.68 MB` total) with SHA-256 verification and enforces strict 100% label--prediction coverage across 20,000-draw paired cluster-bootstrap replay (pointwise 95% and simultaneous Bonferroni intervals, seed `20260401`).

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
  tests/test_external_validation_and_whov3.py
```

(`tests/test_mechanistic.py` exercises PyTorch model layers and requires the optional `train` extra.)

### 2. Independently verify all cohorts, 20,000-draw paired contrasts, split guards, and OWL proofs

```bash
uv run python3 scripts/verify_evaluation_archive.py \
  --out-json results/archive_verified_metrics.json
uv run python3 scripts/build_r12_archives_and_verify.py --verify-only
uv run python3 scripts/run_r5_owl_proof_and_compiler_audit.py \
  --out-dir /tmp/causamr_owl_audit
uv run python3 scripts/evaluate_owl_compiler_scaling.py --check
uv run python3 scripts/run_r12_km_owl2dl_audit.py --verify-archived
```

Pass `--robot-jar /path/to/robot.jar` to `scripts/run_r5_owl_proof_and_compiler_audit.py` to re-run ROBOT/ELK/HermiT live from bundled `ontology/external/*.owl.gz`, or to `scripts/run_r12_km_owl2dl_audit.py` (with `km` on `PATH`) to re-run full OWL 2 DL classification and the `ProbeUnsatClass` witness live. Default offline mode replays from `ontology/robot_reports/elk_subclass_pairs.tsv.gz` and verifies the archived `km` records in `results/r12_km_owl2dl_audit.json` and `ontology/robot_reports/km_*`.

### 3. Export publication figures, LaTeX tables, and macros (optional)

Manuscript sources are maintained separately on Overleaf; all figure and table generator scripts export cleanly to `build/manuscript/` by default (or directly to an external manuscript directory via `--out-dir` / `--out`):

```bash
uv run python3 scripts/build_fig1_architecture.py --out build/manuscript/figures/fig1_architecture.pdf
uv run python3 scripts/build_r12_figures_and_macros.py --out-dir build/manuscript
uv run python3 scripts/build_numbers_and_figures.py --out-dir build/manuscript
# Optionally cross-check an external manuscript checkout against verified archives:
uv run python3 scripts/verify_evaluation_archive.py \
  --check-macros /path/to/overleaf/numbers.tex
```

## Replay Boundary and Maintained Provenance Table

> **Replay boundary:** The archives support observation-level score replay from keyed per-isolate predictions (with strict 100% label--prediction coverage enforced, including all 16 TB zero-label drugs and the paired cluster-bootstrap bedaquiline AUROC CI) for all fitted primary bacterial panels, zero-label ($N=0$) ELK and direct-circuit rankings across all three species, and all ten *S. aureus* leave-determinant-out cohorts. Low-label learning curves are distributed as per-replicate summaries. All seven bacterial derived training and external feature packs plus all three canonical audited mechanistic KG JSONs (`data/kg_{sa,tb,pa}_audited.json.gz`; 10 files, 18.68 MB total, verified by `data/MANIFEST.sha256.json`) are bundled so `scripts/run_r12_{sa_decisive,tb_decisive,pa_clean38,monotone_parity}_orix.py` default to `data/` and `eval_archive/` across all stages (requiring optional PyTorch for training). Rebuilding feature packs from raw FASTA/VCF assemblies, re-running live ontology reasoners, or retraining the cross-kingdom HIV-1 and yeast controls requires upstream downloads from the cited repositories.

| Output / Model Family | Generating Script (in `scripts/` or `causamr/`) | Required Inputs & Bundled / Unbundled Status | Software / Replay Mode |
|---|---|---|---|
| Audited SIO--ARO OWL, circuit spec, v9 KGs, `km` OWL 2 DL audit | `causamr/build_sio_owl_kb.py`, `scripts/run_r12_km_owl2dl_audit.py`, `ontology/robot_reports/km_*` | **Bundled** `ontology/external/{sio-release,aro}.owl.gz` (CC BY 4.0) + local `.ofn` + **bundled** `data/kg_{sa,tb,pa}_audited.json.gz` | `km` (OWL 2 DL) / ROBOT v1.9.7 / OpenJDK 21 (offline closure & audit bundled) |
| Pure-OWL compiler, 312-entry ledger, scaling audit, rewrites, Probe E | `causamr/owl_circuit_compiler.py`, `scripts/run_r5_owl_proof_and_compiler_audit.py`, `scripts/evaluate_owl_compiler_scaling.py` | **Bundled** `ontology/nelly-amr-sio-mechanistic.ofn`, `ontology/robot_reports/elk_subclass_pairs.tsv.gz`, `results/r5_owl_proof_ledger.json` | Pure Python (offline replay; `--robot-jar` live) |
| Canonical-audited bacterial suite (`CausAMR-Monotone`, keyed LDO & $N=0$, TB subunit holdout, 38-locus PA, Monotone FP64 parity) | `scripts/run_r12_sa_decisive_orix.py`, `scripts/run_r12_tb_decisive_orix.py`, `scripts/run_r12_pa_clean38_orix.py`, `scripts/run_r12_monotone_parity_orix.py` | **Bundled** `data/*.json.gz` (7 packs + 3 audited KGs, `data/MANIFEST.sha256.json`) + **bundled** `eval_archive/r12_*_eval.json.gz` | PyTorch >=2.2 + scikit-learn >=1.4 (primary, $N=0$, & LDO replay offline; LC summaries) |
| Core SA / TB / PA / HIV-1 / Yeast historical neural arms | `causamr/benchmark_v9_sio_do.py`, `causamr/benchmark_tb_cryptic.py`, `scripts/run_r2_yeast_fold_internal.py` | **Bundled** bacterial packs & KGs in `data/`; HIV-1/yeast from cited URLs; **bundled** predictions in `eval_archive/` | PyTorch >=2.2 + `causamr` (eval replays offline) |
| Matched SA graph-only, symbol-normalized Null KG, shuffles, & tabular ML | `scripts/run_matched_ablations.py`, `scripts/run_r8_sa_nokg_symnorm_orix.py`, `scripts/run_r9_sa_controls_and_tabular_orix.py` | **Bundled** `data/sa_*.json.gz` + `data/kg_sa_audited.json.gz`; **bundled** predictions in `eval_archive/` | PyTorch >=2.2 + scikit-learn >=1.4 (eval replays offline) |
| 5-study external SA lock & 6-study transportability / CORP / held-out isotonic | `scripts/run_r4_blinded_external_orix.py`, `scripts/r5_transportability_and_corp.py` | **Bundled** `eval_archive/sa_{saudi,blinded_external,6study_joint_clusters}*.json.gz` | Pure Python / NumPy / SciPy / scikit-learn (offline) |
| Publicly tagged external PA (`pa-ext-lock-v1`, 0-line diff vs tag) | `scripts/r6_pa_external/run_r6_pa_external_orix.py`, `scripts/r6_pa_external/fetch_pa_external_labels_after_lock.py` | BV-BRC API (`PRJDB16993` etc.) + `pa-ext-lock-v1` tag; **bundled** locked & evaluated archives | PyTorch >=2.2 (locked archive replays offline) |
| Binary 2026 WHO v3.0 caller & official `TB-Profiler v7.0.1` 552-isolate audit | `scripts/run_r6_tb_whov3_exact_vcf.py` | Raw CRyPTIC minos VCFs + `tb-profiler:7.0.1--pyhdfd78af_0`; **bundled** 552 official calls & 38,422 archive calls | Containerized TB-Profiler v7.0.1 (2-archive offline parity) |
| Live Sierra `HIVDB_9.8` & Rhee 2010 PI audit | `scripts/run_r5_sierra_and_hiv_cutoffs.py` | Stanford Sierra GraphQL API (`HIVDB_9.8`); **bundled** pattern scores & audit JSON | Pure Python (bundled scores replay offline) |
| Full archive + macro verifier, figures, & LaTeX table exporters | `scripts/verify_evaluation_archive.py`, `scripts/build_r12_archives_and_verify.py`, `scripts/build_fig1_architecture.py`, `scripts/build_r12_figures_and_macros.py`, `scripts/build_numbers_and_figures.py` | **Bundled** `eval_archive/`, `results/`, `ontology/`, `data/` | Pure Python (100% offline; manuscript maintained on Overleaf) |

### Saudi `PRJEB59751` 41-Run Comparator Deduplication Manifest (Table S9)

Table S9 reports 22 comparator rows on primary clinical external Saudi *S. aureus* (`PRJEB59751`, $n=582$): 15 unique entries retained from the 38 runs in `results/saudi-prjeb59751-v8-v9-locked-results.json` (2026-12-22 pre-label SHA-256 lock receipt applies to legacy v6 runs only), 2 matched full graph-only arms (`v9_sio_kg_only_full_cal`, `v9_dual_kg_only_full`; `scripts/run_matched_ablations.py`, lock date unrecorded), 1 matched public-1,750 Null KG arm (`v8_mechanistic_no_kg_cal`; `scripts/build_r6_saudi_6study_archive.py`, lock date unrecorded), 1 symbol-normalized Null KG row (`v8_no_kg_symnorm_cal` / `_nodrop_cal`; `scripts/run_r8_sa_nokg_symnorm_orix.py`), and 3 independent non-KG tabular models trained on the bundled public-1,750 symbol matrix (`baseline_{lr,rf,hgb}_sym_cal`; `scripts/run_r9_sa_controls_and_tabular_orix.py`). The deterministic deduplication rule excludes 23 redundant runs from the original 38-run file: 6 uncalibrated `_raw` duplicates of legacy v6 models, 5 superseded legacy v6 mechanistic ablations, 3 superseded v8 predecessors, 1 redundant v9 no-R-GCN hybrid, 1 transductive GNN, 3 unfiltered/lower-identity/non-CLSI duplicate catalogue variants, and 4 secondary legacy non-graph tabular variants.

## Bundled Inputs & Upstream Provenance

- **SIO v1.64** (`ontology/external/sio-release.owl.gz`, CC BY 4.0, decompressed SHA-256 `b06eed118ff809099c1e3772f6b83958264d031a496619f62bf0b0b0b9f6ffce`): `http://semanticscience.org/ontology/sio/v1.64/sio-release.owl`.
- **CARD ARO** (`ontology/external/aro.owl.gz`, CC BY 4.0, OBO date `12:08:2026 11:14`, decompressed SHA-256 `0207b9156898d011cff6397a1cf5b0e178ce7806222c73de875b57a0d0e6b6fc`; upstream header `versionIRI` is null): `https://card.mcmaster.ca/download`.
- **Local mechanistic ontology** (`ontology/nelly-amr-sio-mechanistic.ofn`, SHA-256 `c01597bc30bd17c614ae8ad7104c5f2f22b05874c8ecf51a8faeca1aa4137c5f`): shipped directly in this repository.
- **Genomic & AST datasets:** BV-BRC (`https://www.bv-brc.org/`, BioProjects `PRJEB59751`, `PRJNA633996`, `PRJNA1050907`, `PRJEB24782`, `PRJNA819273`, `PRJDB16993`, PMID `35756053`), CRyPTIC v3.4.1 (`https://doi.org/10.5281/zenodo.15679730`), WHO TB `tbdb` `who_v3` (`https://github.com/jodyphelan/tbdb.git`, commit `52745ee7`, 2026-11-14; official `TB-Profiler v7.0.1` `who_v3` commit `618cf0ff`), Stanford HIVDB (`https://hivdb.stanford.edu/pages/geno-rx-datasets.html`, Sierra `HIVDB_9.8`), 1,002 Yeast (`http://1002genomes.u-strasbg.fr/`), and FungAMR (`https://github.com/Landrylab/FungAMR`).

## Scope and Limitations

- The biophysical circuit is implemented and evaluated in three bacterial pathogens (*S. aureus*, *M. tuberculosis*, and *P. aeruginosa*); HIV-1 and *S. cerevisiae* (high liquid growth control) evaluate the mechanistic KG without a circuit.
- Positive $\mathrm{softplus}$ weights in `CausAMR-Monotone` (`monotone_circuit_readout=True`) guarantee coordinatewise monotonicity of the circuit contribution in real arithmetic ($\partial z_d / \partial z_{\mathrm{do},d,k} > 0$) and bit-for-bit zero cross-drug bleed ($\partial z_{d'} / \partial \mathbf{z}_{\mathrm{do},d} = \mathbf{0}$ for $d' \neq d$, verified via `np.array_equal`), whereas full-input edits can still couple across drugs via shared raw event pooling and attention. Historical unrestricted models (`CausAMR-Unrestricted`) feed $\mathbf{z}_{\mathrm{do},d}$ into $f_{\mathrm{dec}}$ alongside $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$.
- On the pre-registered external *P. aeruginosa* cohort (`pa-ext-lock-v1`, earlier 316-role ontology; 321/405 $\text{Mash}\le 0.005$ and 84/405 $>0.005$ to CV-1387), the primary test favoured Null KG (`0.13270` vs `0.09580`, `+0.03690 [+0.02602, +0.05002]`). The retrospective 38-locus exact-ORF reanalysis (`eval_archive/r12_pa_v2_eval.json.gz`) changed locus coverage, ontology, readout, and calibration together; on CV-OOF-calibrated External-405, calibrated random forest achieved the lowest point estimate (`0.12392`), with the paired interval relative to `CausAMR-Monotone` (`0.12904`) spanning zero (`+0.00511 [-0.00244, +0.01261]`).
- Shared CRyPTIC--WHO v3.0 source overlap remains unmeasured, neural TB models include WHO-derived position-level features, external *S. aureus* predictions were SHA-256-locked locally without a third-party timestamp, and external *P. aeruginosa* records the Git commit date and local UTC request time after verifying tag `pa-ext-lock-v1`.

## License and Citation

Code released under the MIT License (`LICENSE`); bundled upstream SIO and ARO snapshots under CC BY 4.0 (`ontology/external/LICENSES.md`). Machine-readable citation metadata are provided in `CITATION.cff` (v1.7.3).
