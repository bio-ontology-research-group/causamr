# CausAMR

**Predicting drug resistance with an ontology-grounded causal knowledge graph**

CausAMR separates biological semantics from statistical fitting across eight cohorts (*Staphylococcus aureus* public, primary clinical external Saudi `PRJEB59751`, and five-study external BV-BRC united into a six-study transportability cohort; *Mycobacterium tuberculosis*; *Pseudomonas aeruginosa* CV and publicly tagged external `pa-ext-lock-v1`; KG-only HIV-1; and a *Saccharomyces cerevisiae* high-growth control). Release **v1.6.3** supports complete offline replay from archived predictions and bundled ontologies (derived cluster-training packs rebuilt from public cohorts are explicitly marked as unbundled in the provenance table below) and includes:

1. **Prose-definition-audited SIO--ARO OWL ontology, strict IRI-keyed pure-OWL compiler, live ROBOT v1.9.7 ELK/HermiT audit, and 312-entry proof ledger (`causamr/build_sio_owl_kb.py`, `causamr/owl_circuit_compiler.py`, `ontology/robot_reports/`, `results/r5_owl_proof_ledger.json`):** eight SIO--ARO subclass bridge assumptions were adopted after comparing definitions in bundled `ontology/external/{sio-release,aro}.owl.gz` (with direct prose warrants for enzymatic inactivation and explicit scope assumptions for the remaining six bridges in Table S1d; 5 overbroad bridges withdrawn including `ARO_3000159 -> SIO_010497` and `ARO_3000244 -> SIO_000562`; local molecular expression-regulation properties `:negatively_regulates_expression_of` and `:positively_regulates_expression_of` under `SIO_000294` replacing process-domain `SIO_001401`/`SIO_001402` on molecular regulators; multi-chain pumps typed `SIO_010497`, single-chain pumps `SIO_010043`). ELK (0 unsat; 10,925 -> 12,923 direct pairs, 2,037 inferred) and HermiT (19-seed SIO STAR module + local axioms, 0 unsat, 929 dangling ARO warnings, exact `ProbeUnsatClass` contradiction witness) verify all 312/312 proof-ledger entries (165 asserted + 147 derived via Chains 1--6). The standalone compiler keys and deduplicates all role members strictly by declared OWL IRI with a `sanitize_id` bijection guard and fixed-point collision fallback (verified on `ABC`, `DDA`, `BAC`, and `DDD` fixtures in `tests/test_owl_compiler.py`), matching all 312/312 reference roles by canonical ARO IRI (38 via 3 PA aliases) and passing 5/5 bridge rewrites and the inert synthetic OWL fixture.
2. **Primary clinical external Saudi *S. aureus* (`PRJEB59751`, $n=582$, 29 clusters) + unified six-study, four-continent external *S. aureus* cohort ($n=1{,}894$ QC, 49 joint Mash clusters) with architecture-matched circuit-free controls and independent tabular baselines (`scripts/run_r9_sa_controls_and_tabular_orix.py`, `scripts/r5_transportability_and_corp.py`):** compares circuit-free Graph-only against five architecture-matched circuit-free shuffled-KG seeds (both full KG and curated-stripped no-curated KG), the prose-audited SIO--ARO KG sensitivity, independent non-KG tabular baselines trained on the public-1,750 AMRFinderPlus symbol matrix (unbundled `sa-public-ext14-pack.json`; see Replay boundary) with 5-fold lineage-blocked validation-only calibration (`baseline_lr_sym_cal`, `baseline_rf_sym_cal`, `baseline_hgb_sym_cal`), symbol-normalized Null KG controls, legacy Shuffled+reindexed (verified to retain 100% exact input-to-role circuit incidence in `tests/test_causamr_circuit.py`), exploratory 13-endpoint tobramycin omission and per-drug contribution breakdown, exact in-sample CORP/PAV decomposition alongside 5-fold joint-cluster grouped-CV held-out isotonic calibration, unified distant-lineage (`Mash >= 0.005`, $n=199$) and label-source sensitivities, and bootstrap seed `20261228` across Main Table 2 and 5-study/6-study Tables S7--S7b (the 5-study pooled CARD coding-sensitivity rows in Table S13 use seed `20261227`).
3. **Binary and 5-fold OOF frequency-recalibrated 2026 WHO v3.0 calling on 38,422 CRyPTIC *M. tuberculosis* isolates verified against official `TB-Profiler v7.0.1` (`scripts/run_r6_tb_whov3_exact_vcf.py`, `results/r7_tbprofiler_v7_official_audit.json`, `eval_archive/tb_tbp7_552_official_calls.json.gz`):** `who_v3` `mutations.json` + `rules.yml` scored from raw minos VCFs (100.0% coverage across 277,208 graded tests; `4,734/4,735` = `99.98%` two-state agreement vs unmodified `TB-Profiler v7.0.1` across 500 stratified isolates, reproducible offline via embedded `idx_of_sid`), paired with 5-fold out-of-fold drug-specific empirical frequency recalibration refitting all 150 fold-by-drug frequencies inside every cluster-bootstrap draw (`scripts/verify_evaluation_archive.py`), plus 52 held-out *Rv0678*--*mmpL5/S5* double-mutants (`0/32` BDQ FP and `0/33` CFZ FP for no-curated CausAMR and L2-LR; `0/32` BDQ FP and `1/33` CFZ FP for official `TB-Profiler v7.0.1` on an *mmpS5* LoF carrier).
4. **Pre-registered external *P. aeruginosa* cohort ($n=405$ QC, 143 Mash clusters, 0 CV overlap; `pa-ext-lock-v1`, byte-identical to locked tag) + complete $2\times 2$ curated-by-circuit interaction and exploratory post-repair 312-role sensitivity (`eval_archive/pa_external_eval.json.gz`, `eval_archive/pa_external_predictions_locked.json.gz`, `eval_archive/pa_external_post_repair_sensitivity.json.gz`):** keeps the locked 316-role pre-registration (`pa-ext-lock-v1`, commit `3ef16735`, `2026-12-29T10:04:59Z`, retrieved `2026-12-29T10:05:17Z`, 4,457 direct-binary observations, 0 MIC conversions) cleanly separated from the exploratory 312-role post-repair comparison, reports the full curated-input ablation definition (signed $\phi_{8..9}$, $s_{\mathrm{cur}}$, pooled curated channel, and curated R-GCN edges) and paired curated-by-circuit interaction contrast, and preserves all four pre-registered Holm--Bonferroni tests strictly for the locked version.
5. **Self-contained offline verification with live numerical checking of archives, KG pairs, non-JSON files, and scalar-leaf JSON paths (`scripts/verify_evaluation_archive.py`, `ontology/external/`):** bundles CC BY 4.0 SIO v1.64 (`sio-release.owl.gz`), CARD ARO (`aro.owl.gz`), `LICENSES.md`, saved 12,923-pair ELK closure, verbatim ROBOT logs, and all portable training/ablation/merger scripts under `scripts/` (zero `common.knowledge.neural.mechanistic` imports or host-specific paths, enforced by `tests/test_external_validation_and_whov3.py`). The verifier syncs and checks `assertion_preserving_deduction_eval.json.gz` `owl_provenance` against `results/r5_owl_proof_ledger.json`, verifies archive-derived macros, all five KG node/edge pairs, and four non-JSON report/dictionary files supplying five counts numerically, and resolves every remaining used LaTeX macro strictly to scalar leaf paths (rejecting containers, missing leaves, and tampered KG/non-JSON counts in `tests/test_archive_schema_and_semantics.py`).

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
uv run python3 scripts/run_r5_owl_proof_and_compiler_audit.py \
  --out-dir /tmp/causamr_owl_audit
```

Pass `--robot-jar /path/to/robot.jar` to `run_r5_owl_proof_and_compiler_audit.py` to re-run ROBOT/ELK/HermiT live from bundled `ontology/external/*.owl.gz`; default offline mode replays from `ontology/robot_reports/elk_subclass_pairs.tsv.gz`.

### 3. Rebuild all LaTeX macros, generated tables, publication figures, and manuscripts

```bash
uv run python3 scripts/build_fig1_architecture.py
uv run python3 scripts/build_numbers_and_figures.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
(cd paper && pdflatex supplement && pdflatex supplement)
```

## Maintained Provenance Table (Models, Summary Artifacts, Scripts, Inputs, and Replay Boundary)

> **Replay boundary:** Evaluation metrics, statistical tests, tables, figures, manuscripts, and pure-OWL compiler/proof-ledger audits replay **100% offline** from the bundled `eval_archive/`, `results/`, and `ontology/` files. Derived cluster-level training packs (`sa-public-ext14-pack.json`, `tb_cryptic_pack.json.gz`, `pa_pack.json.gz`, etc.) are **not bundled** in Git due to file size; regenerating training runs from scratch requires rebuilding those packs from the cited public source datasets below, so readers cannot verify from the public release alone that predictors used identical training features.

| Output / Model Family | Generating Script (in `scripts/` or `causamr/`) | Required Inputs & Bundled / Unbundled Status | Software / Replay Mode |
|---|---|---|---|
| Audited SIO--ARO OWL, circuit spec, v9 KGs | `causamr/build_sio_owl_kb.py` | **Bundled** `ontology/external/{sio-release,aro}.owl.gz` (CC BY 4.0) + local `.ofn` | ROBOT v1.9.7 / OpenJDK 21 (offline closure bundled) |
| Pure-OWL compiler, 312-entry ledger, rewrites, Probe E | `causamr/owl_circuit_compiler.py`, `scripts/run_r5_owl_proof_and_compiler_audit.py` | **Bundled** `ontology/nelly-amr-sio-mechanistic.ofn`, `ontology/robot_reports/elk_subclass_pairs.tsv.gz` | Pure Python (offline replay; `--robot-jar` live) |
| Core SA / TB / PA / HIV-1 / Yeast neural arms | `causamr/benchmark_v9_sio_do.py`, `causamr/benchmark_tb_cryptic.py`, `scripts/run_r2_yeast_fold_internal.py` | **Unbundled** derived packs rebuilt from public BV-BRC, CRyPTIC v3.4.1, HIVDB, 1002Y (URLs below); **bundled** predictions in `eval_archive/` | PyTorch >=2.2 + `causamr` (eval replays offline) |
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
- The additive circuit skip $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ has a positive slope in $\Delta_{\mathrm{do},d}$, whereas the nonlinear decoder $f_{\mathrm{dec}}$ reads $\mathbf{z}_{\mathrm{do},d}$ through unrestricted weights.
- On the pre-registered external *P. aeruginosa* cohort (`pa-ext-lock-v1`, earlier 316-role ontology; 321/405 $\text{Mash}\le 0.005$ and 84/405 $>0.005$ to CV-1387), the primary test favoured Null KG (`0.13270` vs `0.09580`), coinciding with a meropenem prevalence drop (`56.3%` to `29.1%`), common sequence differences relative to PAO1 mapped to activator gain (`mexT|F172I` 99.0%, `parS|H398R` 94.3%), and `PAO1_LOF:oprD` flags in `288/405` (`71.1%`) isolates whose observed carbapenem resistance rates matched unflagged isolates. Within the locked $2\times 2$ design, the earlier locked circuit lowered Brier over matched full graph-only (`-0.00970`, $p_{\mathrm{Holm}}=0.0031$), whereas without curated inputs (removing signed $\phi_{8..9}$, $s_{\mathrm{cur}}$, the pooled curated channel, and curated R-GCN edges) the estimated difference was `-0.00003 [-0.00574, +0.00578]` and the exploratory paired curated-by-circuit interaction was `-0.00967 [-0.01749, -0.00159]`. Exploratory 312-role sensitivities are stored separately in `eval_archive/pa_external_post_repair_sensitivity.json.gz` (unfiltered `0.14275` full [`+0.00035` vs locked graph], `0.12535` no-curated [`-0.00693`]; masking 20 ubiquitous non-target CV-1387 polymorphisms at $\ge 25\%$: `0.13493` full [`-0.00782` vs unfiltered, improving 5/5 $\beta$-lactams], `0.13037` no-curated). Local ARDaP SQLite queries failed on a missing `Var_type` column in `Variants_SNP_indel`.
- Shared CRyPTIC--WHO v3.0 source overlap remains unmeasured, external *S. aureus* predictions were SHA-256-locked locally without a third-party timestamp, and external *P. aeruginosa* records the Git commit date and local UTC request time after verifying tag `pa-ext-lock-v1`.

## License and Citation

Code released under the MIT License (`LICENSE`); bundled upstream SIO and ARO snapshots under CC BY 4.0 (`ontology/external/LICENSES.md`). Machine-readable citation metadata are provided in `CITATION.cff` (v1.6.3).
