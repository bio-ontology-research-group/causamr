# CausAMR

**Predicting drug resistance with an ontology-grounded causal knowledge graph**

CausAMR separates formal biological semantics from statistical fitting across three primary bacterial pathogens (*Staphylococcus aureus*, *Mycobacterium tuberculosis*, and *Pseudomonas aeruginosa*; 44,682 archived bacterial entries [44,768 QC] across six cohorts, plus cross-kingdom KG-only controls on HIV-1 and *Saccharomyces cerevisiae*). Release **v1.7.0** bundles all seven gzipped bacterial derived training and external feature packs under `data/` (with `data/MANIFEST.sha256.json`), the upstream CC BY 4.0 SIO/ARO ontologies, and lossless evaluation archives so that both evaluation verification and bacterial feature provenance replay **100% offline**:

1. **Prose-definition-audited canonical 312-role SIO--ARO ontology, pure-OWL compiler, and proof ledger (`causamr/build_sio_owl_kb.py`, `causamr/owl_circuit_compiler.py`, `ontology/robot_reports/`, `results/r5_owl_proof_ledger.json`, `results/r12_owl_compiler_method_eval.json`):** eight SIO--ARO subclass bridge assumptions were adopted after auditing definitions in bundled `ontology/external/{sio-release,aro}.owl.gz` (5 overbroad bridges excluded; local molecular expression-regulation properties under `SIO_000294`; multi-chain pumps typed `SIO_010497`, single-chain pumps `SIO_010043`). Offline ROBOT v1.9.7 ELK (0 unsat; 10,925 -> 12,923 direct pairs, 2,037 inferred) and scoped HermiT (19-seed SIO STAR module + local axioms, 0 unsat, exact `ProbeUnsatClass` witness) verify all 312/312 proof-ledger entries (165 asserted + 147 derived via Chains 1--6; across the eight regulatory modules, 71 atomic axioms and property chains compile into 146 derived roles, 2.06x aggregate and up to 3.43x on `MexAB-OprM`).
2. **Strictly monotone drug-local circuit fusion with bit-exact float64 NumPy parity (`causamr/model.py`, `causamr/numpy_fp64.py`, `tests/test_causamr_circuit.py`):** `CausAMR-Monotone` (`monotone_circuit_readout=True`) excludes all six circuit channels $\mathbf{z}_{\mathrm{do},d}$ from the nonlinear multilayer perceptron $f_{\mathrm{dec}}$ and routes them exclusively through per-drug $\mathrm{softplus}$ weights outside $f_{\mathrm{dec}}$, guaranteeing strict circuit-channel sign monotonicity ($\partial z_d / \partial z_{\mathrm{do},d,k} > 0$) and bit-for-bit zero cross-drug bleed ($\partial z_{d'} / \partial \mathbf{z}_{\mathrm{do},d} = \mathbf{0}$ for $d' \neq d$) under arbitrary neural weights (tested adversarially in `tests/test_causamr_circuit.py`).
3. **Canonical-audited external *S. aureus* transfer, leave-determinant-out transfer, and low-label scaling (`eval_archive/r12_sa_audited_eval.json.gz`, `scripts/run_r12_sa_decisive_orix.py`):** evaluates `CausAMR-Monotone`, matched `Graph-only`, 10 audited 5-seed circuit-free shuffles (±curated), symbol-normalized `Null KG`, filtered `CARD RGI`, and calibrated `L2-LR`/`RF`/`HistGBT` on one canonical 312-role ontology across five external BV-BRC studies (`n=1,287` 4D / `n=1,296` 13D) and clinical Saudi `PRJEB59751` (`n=582`, 11D), plus phenotype-blind leave-determinant-out (`ermB`, `fus` family, `tetL`, `lnu/lsa`), zero-label ($N=0$) untrained circuit ranking, and cluster-blocked learning curves ($N=50$--1,750).
4. **Phenotype-blind zero-shot multi-subunit epistasis and OWL-chain isolation in *M. tuberculosis* (`eval_archive/r12_tb_decisive_eval.json.gz`, `scripts/run_r12_tb_decisive_orix.py`, `eval_archive/tb_tbp7_552_official_calls.json.gz`):** withholds all 505 *mmpL5*/*mmpS5* LoF isolates from every training fold and scores all 885 held-out bedaquiline locus variants (418 R / 467 S), 645 *Rv0678* carriers, 32 double mutants, and 12,015 CRyPTIC tests across 9 matched arms—isolating strictly significant gains for ELK Chains 1--6 (`Monotone NC` vs `Asserted-only NC`), the circuit (`Monotone NC` vs `Graph-only NC`), and strict monotonicity (`Monotone NC` vs `Unrestricted NC`)—alongside canonical 16D monotone CV (`0.04149` / 15D `0.04120` vs verified 2026 WHO v3.0 / official `TB-Profiler v7.0.1`), 16D zero-label ranking (BDQ AUROC `0.7451` vs WHO v3.0 `0.7305`), and Fold-0 low-label scaling (`N=250`--5,000).
5. **Clean 38-locus exact-ORF *P. aeruginosa* rebuild at matched batch size 64 alongside preserved `pa-ext-lock-v1` (`eval_archive/r12_pa_v2_eval.json.gz`, `results/pa_38loci_v2_audit.json`, `scripts/rebuild_pa_38loci_v2.py`, `scripts/run_r12_pa_clean38_orix.py`):** preserves the publicly tagged `pa-ext-lock-v1` locked archives with **0-line diff** while providing exact-ORF calling across all 38 PAO1 loci (eliminating 15--36% legacy contig-extrapolation false LoFs, recovering all 11 efflux subunits, and fixing ARDaP v2 external AUROC to `0.7099`), evaluated uniformly at batch size 64 across CV-1387, External-405 (raw and CV-OOF temperature-scaled), 5 circuit-free shuffled seeds, zero-label ranking, and low-label learning curves (`N=100`--1,387).
6. **Bundled bacterial derived feature packs & complete offline verification (`data/MANIFEST.sha256.json`, `scripts/build_r12_archives_and_verify.py`, `scripts/verify_evaluation_archive.py`):** bundles all seven gzipped bacterial training and external feature packs (`17.28 MB` total) with SHA-256 verification and provides 20,000-draw paired cluster-bootstrap replay plus live numerical verification of every macro in `paper/numbers.tex` and `paper/numbers_r12.tex`.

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

### 2. Independently verify all eight cohorts, 6-study transportability/CORP, WHO v3.0, pre-registered external PA, split guards, and LaTeX macros

```bash
uv run python3 scripts/verify_evaluation_archive.py \
  --out-json results/archive_verified_metrics.json
uv run python3 scripts/build_r12_archives_and_verify.py --verify-only
uv run python3 scripts/run_r5_owl_proof_and_compiler_audit.py \
  --out-dir /tmp/causamr_owl_audit
```

Pass `--robot-jar /path/to/robot.jar` to `run_r5_owl_proof_and_compiler_audit.py` to re-run ROBOT/ELK/HermiT live from bundled `ontology/external/*.owl.gz`; default offline mode replays from `ontology/robot_reports/elk_subclass_pairs.tsv.gz`.

### 3. Rebuild all LaTeX macros, generated tables, publication figures, and manuscripts

```bash
uv run python3 scripts/build_fig1_architecture.py
uv run python3 scripts/build_r12_figures_and_macros.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
(cd paper && pdflatex supplement && pdflatex supplement)
```

## Maintained Provenance Table (Models, Summary Artifacts, Scripts, Inputs, and Replay Boundary)

> **Replay boundary:** Evaluation metrics, statistical tests, tables, figures, manuscripts, pure-OWL compiler/proof-ledger audits, **and all seven gzipped bacterial derived training and external feature packs** (`data/sa_public_ext14_pack.json.gz`, `data/sa_public_heldout_features.json.gz`, `data/sa_saudi_features.json.gz`, `data/sa_blinded_5study_features.json.gz`, `data/tb_cryptic_pack.json.gz`, `data/pa_pack_v2_cv1387.json.gz`, `data/pa_pack_v2_ext405.json.gz`; 17.28 MB total, verified by `data/MANIFEST.sha256.json`) are **bundled** in release v1.7.0 so readers can verify both feature identity across neural/tabular models and full end-to-end retraining offline. Only raw FASTA/VCF sequence archives and the cross-kingdom HIV-1/yeast upstream tables require external downloads from the cited repositories.

| Output / Model Family | Generating Script (in `scripts/` or `causamr/`) | Required Inputs & Bundled / Unbundled Status | Software / Replay Mode |
|---|---|---|---|
| Audited SIO--ARO OWL, circuit spec, v9 KGs | `causamr/build_sio_owl_kb.py` | **Bundled** `ontology/external/{sio-release,aro}.owl.gz` (CC BY 4.0) + local `.ofn` | ROBOT v1.9.7 / OpenJDK 21 (offline closure bundled) |
| Pure-OWL compiler, 312-entry ledger, rewrites, Probe E | `causamr/owl_circuit_compiler.py`, `scripts/run_r5_owl_proof_and_compiler_audit.py` | **Bundled** `ontology/nelly-amr-sio-mechanistic.ofn`, `ontology/robot_reports/elk_subclass_pairs.tsv.gz` | Pure Python (offline replay; `--robot-jar` live) |
| Canonical-audited bacterial suite (`CausAMR-Monotone`, leave-determinant-out, TB zero-shot subunit holdout, clean 38-locus PA, low-label scaling) | `scripts/run_r12_sa_decisive_orix.py`, `scripts/run_r12_tb_decisive_orix.py`, `scripts/run_r12_pa_clean38_orix.py`, `scripts/rebuild_pa_38loci_v2.py` | **Bundled** `data/*.json.gz` (7 packs, `data/MANIFEST.sha256.json`) + **bundled** `eval_archive/r12_*_eval.json.gz` | PyTorch >=2.2 + scikit-learn >=1.4 (verification 100% offline) |
| Core SA / TB / PA / HIV-1 / Yeast historical neural arms | `causamr/benchmark_v9_sio_do.py`, `causamr/benchmark_tb_cryptic.py`, `scripts/run_r2_yeast_fold_internal.py` | **Bundled** bacterial packs in `data/`; HIV-1/yeast rebuilt from cited public URLs; **bundled** predictions in `eval_archive/` | PyTorch >=2.2 + `causamr` (eval replays offline) |
| Matched SA graph-only & hybrid controls | `scripts/run_matched_ablations.py`, `scripts/build_r6_saudi_6study_archive.py` | **Unbundled** derived `sa-public-ext14-pack.json` + Saudi `PRJEB59751` assemblies; **bundled** predictions in `eval_archive/` | PyTorch >=2.2 + `causamr` (eval replays offline) |
| Symbol-normalized Null KG & OOV audit (`r8_sa_nokg_symnorm_audit.json`) | `scripts/run_r8_sa_nokg_symnorm_orix.py` | **Unbundled** derived `sa-public-ext14-pack.json` + SA AMRFinderPlus features; **bundled** predictions & audit JSON | PyTorch >=2.2 + `causamr` (eval replays offline) |
| Circuit-free 5-seed Shuffled (±curated), audited SIO KG, & independent tabular ML (`r9_sa_controls_and_tabular_summary.json`) | `scripts/run_r9_sa_controls_and_tabular_orix.py` | **Unbundled** derived `sa-public-ext14-pack.json` + SA features; **bundled** predictions & audited SA KG outputs | PyTorch >=2.2 + scikit-learn >=1.4 (eval replays offline) |
| TB `baseline_l2_logistic` archive export, audited-SIO SA CausAMR+circuit, & PA polymorphism-filtered 312-role sensitivity (`r10_orix_summary.json`) | `scripts/run_r10_tb_lr_pa_poly_sa_audited_orix.py` | **Unbundled** derived CRyPTIC/SA/PA packs; **bundled** predictions in `eval_archive/` & audit JSON | PyTorch >=2.2 + scikit-learn >=1.4 (eval replays offline) |
| Repaired 312-role TB & PA retraining + 417-case TB counterfactuals & 50-isolate PA swaps (`r8_repaired_tb_pa_summary.json`) | `scripts/run_r8_repaired_owl_tb_pa_orix.py` | **Unbundled** derived CRyPTIC/PA packs; **bundled** predictions & summary JSON | PyTorch >=2.2 + `causamr` (eval replays offline) |
| Archive assembly & ledger-synced `owl_provenance` | `scripts/merge_r8_retrained_archives.py` | **Unbundled** upstream ORIX `.json.gz` raw predictions + **bundled** `results/r5_owl_proof_ledger.json` | Pure Python (portable via `CAUSAMR_*` env vars) |
| 5-study external SA lock & 6-study transportability / CORP / held-out isotonic | `scripts/run_r4_blinded_external_orix.py`, `scripts/r5_transportability_and_corp.py` | **Bundled** `eval_archive/sa_{saudi,blinded_external,6study_joint_clusters}*.json.gz` | Pure Python / NumPy / SciPy / scikit-learn (offline) |
| Publicly tagged external PA (`pa-ext-lock-v1`, 0-line diff vs tag) | `scripts/r6_pa_external/run_r6_pa_external_orix.py`, `scripts/r6_pa_external/fetch_pa_external_labels_after_lock.py` | BV-BRC API (`PRJDB16993` etc.) + `pa-ext-lock-v1` tag; **bundled** locked & evaluated archives | PyTorch >=2.2 (locked archive replays offline) |
| Binary 2026 WHO v3.0 caller & official `TB-Profiler v7.0.1` 552-isolate audit (`r7_tbprofiler_v7_official_audit.json`) | `scripts/run_r6_tb_whov3_exact_vcf.py` | **Unbundled** CRyPTIC minos VCFs + `tb-profiler:7.0.1--pyhdfd78af_0`; **bundled** 552 official calls & 38,422 archive calls | Containerized TB-Profiler v7.0.1 (2-archive offline parity) |
| Factorial deduction & zero-label TB ranking | `scripts/run_r5_factorial_deduction_and_zeroshot.py` | **Unbundled** derived CRyPTIC/PA/SA packs; **bundled** evaluation archives | PyTorch >=2.2 (archives replay offline) |
| Live Sierra `HIVDB_9.8` & Rhee 2010 PI audit (`r5_sierra_hivdb98_validation.json`) | `scripts/run_r5_sierra_and_hiv_cutoffs.py` | Stanford Sierra GraphQL API (`HIVDB_9.8`); **bundled** pattern scores & audit JSON | Pure Python (bundled scores replay offline) |
| Saudi clinical callers & fixed-weight swaps (`saudi_582_clean_interchange.json`, `faithfulness_interchange_results.json`) | `scripts/predict_saudi_clinical_callers.py`, `causamr/evaluate_saudi_v8_v9_locked.py` | **Bundled** caller wrapper + **unbundled** Saudi `PRJEB59751` feature pack; **bundled** interchange JSONs | PyTorch >=2.2 / Pure Python |
| Full archive + macro verifier, figures, & LaTeX tables | `scripts/verify_evaluation_archive.py`, `scripts/build_fig1_architecture.py`, `scripts/build_numbers_and_figures.py` | **Bundled** `eval_archive/`, `results/`, `ontology/` | Pure Python + pdflatex/bibtex (100% offline) |

### Saudi `PRJEB59751` 41-Run Comparator Deduplication Manifest (Table S9)

Table S9 reports 22 comparator rows on primary clinical external Saudi *S. aureus* (`PRJEB59751`, $n=582$): 15 unique entries retained from the 38 runs in `results/saudi-prjeb59751-v8-v9-locked-results.json` (2026-12-22 pre-label SHA-256 lock receipt applies to legacy v6 runs only), 2 matched full graph-only arms (`v9_sio_kg_only_full_cal`, `v9_dual_kg_only_full`; `scripts/run_matched_ablations.py`, lock date unrecorded), 1 matched public-1,750 Null KG arm (`v8_mechanistic_no_kg_cal`; `scripts/build_r6_saudi_6study_archive.py`, lock date unrecorded), 1 symbol-normalized Null KG row (`v8_no_kg_symnorm_cal` / `_nodrop_cal`; `scripts/run_r8_sa_nokg_symnorm_orix.py`), and 3 independent non-KG tabular models trained on the public-1,750 symbol matrix (`baseline_{lr,rf,hgb}_sym_cal`; `scripts/run_r9_sa_controls_and_tabular_orix.py`; unbundled `sa-public-ext14-pack.json`, see Replay boundary). The deterministic deduplication rule excludes 23 redundant runs from the original 38-run file: 6 uncalibrated `_raw` duplicates of legacy v6 models, 5 superseded legacy v6 mechanistic ablations (retaining `v6_ext14_mechanistic_no_kg_cal` alongside `v8_mechanistic_no_kg_cal`), 3 superseded v8 predecessors (`v8_dual_full`, `v8_dual_oof_best`, `v8_mechanistic_no_rgcn_cal`; retaining `v8_mechanistic_full_cal`), 1 redundant v9 no-R-GCN hybrid (`v9_dual_sio_do_no_rgcn`), 1 transductive GNN (`amr_gnn_ext14_transductive`, which uses test-set graph connectivity; retaining inductive `amr_gnn_ext14_inductive`), 3 unfiltered/lower-identity/non-CLSI duplicate catalogue variants (`card_rgi_6_0_8_raw`, `resfinder_abricate_80`, `catalogue_18drug_strict_empirical`), and 4 secondary legacy non-graph tabular variants (`amrfinder_ext14_raw_logistic`, `amrfinder_ext14_raw_rf`, `fistarol_ext14_presence_logistic`, `fistarol_ext14_presence_rf`; retaining `fistarol_ext14_presence_gbt` alongside the new calibrated symbol-matrix tabular baselines).

## Bundled Inputs & Upstream Provenance

- **SIO v1.64** (`ontology/external/sio-release.owl.gz`, CC BY 4.0, decompressed SHA-256 `b06eed118ff809099c1e3772f6b83958264d031a496619f62bf0b0b0b9f6ffce`): `http://semanticscience.org/ontology/sio/v1.64/sio-release.owl`.
- **CARD ARO** (`ontology/external/aro.owl.gz`, CC BY 4.0, OBO date `12:08:2026 11:14`, decompressed SHA-256 `0207b9156898d011cff6397a1cf5b0e178ce7806222c73de875b57a0d0e6b6fc`; upstream header `versionIRI` is null): `https://card.mcmaster.ca/download`.
- **Local mechanistic ontology** (`ontology/nelly-amr-sio-mechanistic.ofn`, SHA-256 `c01597bc30bd17c614ae8ad7104c5f2f22b05874c8ecf51a8faeca1aa4137c5f`): shipped directly in this repository (1,212 profile-EL occurrence lines covering 83 distinct undeclared external IRIs across 4 ontologies: 57 ARO, 19 SIO, 5 RO, 2 BFO).
- **Genomic & AST datasets:** BV-BRC (`https://www.bv-brc.org/`, BioProjects `PRJEB59751`, `PRJNA633996`, `PRJNA1050907`, `PRJEB24782`, `PRJNA819273`, `PRJDB16993`, PMID `35756053`), CRyPTIC v3.4.1 (`https://doi.org/10.5281/zenodo.15679730`), WHO TB `tbdb` `who_v3` (`https://github.com/jodyphelan/tbdb.git`, commit `52745ee7`, 2026-11-14; official `TB-Profiler v7.0.1` `who_v3` commit `618cf0ff`), Stanford HIVDB (`https://hivdb.stanford.edu/pages/geno-rx-datasets.html`, Sierra `HIVDB_9.8`), 1,002 Yeast (`http://1002genomes.u-strasbg.fr/`), and FungAMR (`https://github.com/Landrylab/FungAMR`).

## Scope and Limitations

- The biophysical circuit is implemented and evaluated in three bacterial pathogens (*S. aureus*, *M. tuberculosis*, and *P. aeruginosa*); HIV-1 and *S. cerevisiae* (high liquid growth control) evaluate the mechanistic KG without a circuit.
- `CausAMR-Monotone` (`monotone_circuit_readout=True`) guarantees strict circuit-channel monotonicity ($\partial z_d / \partial z_{\mathrm{do},d,k} > 0$) and bit-for-bit zero cross-drug bleed ($\partial z_{d'} / \partial \mathbf{z}_{\mathrm{do},d} = \mathbf{0}$ for $d' \neq d$) for the circuit term in Main Eq.~(9), whereas full-input edits can still couple across drugs via shared raw event pooling and attention. Historical unrestricted models (`CausAMR-Unrestricted`) feed $\mathbf{z}_{\mathrm{do},d}$ into $f_{\mathrm{dec}}$ alongside $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$.
- On the pre-registered external *P. aeruginosa* cohort (`pa-ext-lock-v1`, earlier 316-role ontology; 321/405 $\text{Mash}\le 0.005$ and 84/405 $>0.005$ to CV-1387), the primary test favoured Null KG (`0.13270` vs `0.09580`), coinciding with a meropenem prevalence drop (`56.3%` to `29.1%`), common sequence differences relative to PAO1 mapped to activator gain (`mexT|F172I` 99.0%, `parS|H398R` 94.3%), and `PAO1_LOF:oprD` flags in `288/405` (`71.1%`) isolates whose observed carbapenem resistance rates matched unflagged isolates. Within the locked $2\times 2$ design, the earlier locked circuit lowered Brier over matched full graph-only (`-0.00970`, $p_{\mathrm{Holm}}=0.0031$), whereas without curated inputs (removing signed $\phi_{8..9}$, $s_{\mathrm{cur}}$, the pooled curated channel, and curated R-GCN edges) the estimated difference was `-0.00003 [-0.00574, +0.00578]` and the exploratory paired curated-by-circuit interaction was `-0.00967 [-0.01749, -0.00159]`. Exploratory 312-role sensitivities are stored separately in `eval_archive/pa_external_post_repair_sensitivity.json.gz` (unfiltered `0.14275` full [`+0.00035` vs locked graph], `0.12535` no-curated [`-0.00693`]; masking 20 ubiquitous non-target CV-1387 polymorphisms at $\ge 25\%$: `0.13493` full [`-0.00782` vs unfiltered, improving 5/5 $\beta$-lactams], `0.13037` no-curated). Local ARDaP SQLite queries failed on a missing `Var_type` column in `Variants_SNP_indel`.
- Shared CRyPTIC--WHO v3.0 source overlap remains unmeasured, external *S. aureus* predictions were SHA-256-locked locally without a third-party timestamp, and external *P. aeruginosa* records the Git commit date and local UTC request time after verifying tag `pa-ext-lock-v1`.

## License and Citation

Code released under the MIT License (`LICENSE`); bundled upstream SIO and ARO snapshots under CC BY 4.0 (`ontology/external/LICENSES.md`). Machine-readable citation metadata are provided in `CITATION.cff` (v1.7.0).
