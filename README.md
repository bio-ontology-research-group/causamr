# CausAMR

**Predicting drug resistance with an ontology-grounded causal knowledge graph**

CausAMR separates biological semantics from statistical fitting across seven cohorts (*Staphylococcus aureus* public, Saudi, and locally pre-locked five-study external; *Mycobacterium tuberculosis*; *Pseudomonas aeruginosa*; KG-only HIV-1; and a *Saccharomyces cerevisiae* high-growth control). Release v1.3.0 adds: (i) a standalone pure-OWL circuit compiler (`causamr/owl_circuit_compiler.py`) emitting a complete 316-entry checkable proof ledger (`results/r5_owl_proof_ledger.json`), canonical ARO-IRI and raw-spelling bidirectional diffs against shipped circuits, inert synthetic OWL tests, 5/5 individual and combined rewrite checks through the complete compiler, and exact HermiT witness verification (`ProbeUnsatClass` in `ontology/robot_reports/robot_hermit_probeE.log`); (ii) a $2\times 3$ cross-study transportability matrix (native 13-drug vs shared 4-drug $\times$ pooled / equal-5-study / equal-4-multi-cluster with 20,000 shared-cluster bootstrap draws across all 47 clusters) and exact pooled CORP/PAV calibration--discrimination decomposition ($\Delta\mathrm{BS} = \Delta\mathrm{MCB} - \Delta\mathrm{DSC}$, `scripts/r5_transportability_and_corp.py`); (iii) a $2\times 2$ factorial control separating KG alignment edges, lexical keyword alignments, and full vs direct-assertion reduced circuit structures; (iv) returned-only and distinct-pattern live Sierra `HIVDB_9.8` validation (`eval_archive/sierra_hivdb98_pattern_scores.json.gz`) plus exploratory Rhee et al. (2010) drug-specific protease-inhibitor cutoff sensitivity; and (v) the locally locked external prediction archive (`eval_archive/blinded_external_predictions_locked.json.gz`), lossless zero-label TB bedaquiline/clofazimine ranking archive (`eval_archive/tb_zeroshot_bdq_eval.json.gz`), and hardened macro-mutation and endpoint-completeness verification guards.

## Semantics and Architecture

1. **Static KG builder vs standalone pure-OWL compiler (`causamr/build_sio_owl_kb.py`, `causamr/owl_circuit_compiler.py`, `ontology/`)**: Local entity classes (128 gene-prefixed product/determinant classes: 62 SIO protein `SIO_010043`, 30 SIO enzyme `SIO_010343`, 34 ARO, 2 local; zero direct SIO gene parents) and separate SIO biological-process classes are classified offline with ELK (pinned SIO v1.64 modified 2026-12-23, ARO OBO date 2026-08-12; merged ontology outside the OWL 2 EL profile) and checked with HermiT on the SIO STAR module (24 seed terms) plus local axioms (0 SPARQL `owl:Nothing` unsatisfiable classes on both ELK and HermiT; verbatim logs `robot_elk_reason.log`, `robot_hermit_reason.log`, and `robot_hermit_probeE.log` under `ontology/robot_reports/`). The KG builder combines curated pathogen specifications, ELK ARO--SIO alignments, and lexical mechanism alignments (9 TB, 7 PA, 0 SA). Independently, `causamr/owl_circuit_compiler.py` compiles `drugs`, `per_drug_roles`, `complexes`, and `chromosomal_inactivators` strictly from `.ofn` + ELK closure with a 316-entry checkable proof ledger (170 direct + 146 from Chains 1--4), exact canonical ARO-IRI equivalence across all 316/316 roles against shipped v9 circuits (including 38 roles under 3 PA slash-vs-underscore aliases; raw spelling and metadata diffs reported explicitly), 5/5 individual and combined rewrite invariance through the complete compiler, and exact HermiT witness detection (`ProbeUnsatClass`).
2. **Differentiable biophysical circuit (`causamr/do_intervention.py`)**: Evaluates intracellular drug efficacy under genomic interventions $\mathrm{do}(V)$ in *S. aureus*, *M. tuberculosis*, and *P. aeruginosa*. For every finite parameter vector $\theta \in \mathbb{R}^P$, $\Delta_{\mathrm{do},d}(V)$ gives exact zero on wild type and unlinked variants, strictly increases under repressor LoF on an unsaturated linked complex, and strictly decreases upon obligate subunit disruption (verified across 200 random parameter draws in `tests/test_archive_schema_and_semantics.py`). Includes an exact pure-NumPy float64 twin (`forward_do_circuit_numpy_fp64`).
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

### 1. Run the four PyTorch-free unit test modules

```bash
uv run --extra dev pytest -q \
  tests/test_outer_evaluation.py \
  tests/test_causamr_circuit.py \
  tests/test_owl_compiler.py \
  tests/test_archive_schema_and_semantics.py
```

(`tests/test_mechanistic.py` exercises PyTorch model layers and requires the optional `train` extra.)

### 2. Independently verify all seven cohorts, transportability/CORP decomposition, 24 contrasts, factorial deduction, clinical metrics, split guards, and LaTeX macros

```bash
uv run python3 scripts/verify_evaluation_archive.py \
  --out-json results/archive_verified_metrics.json
```

This script reads only local compressed per-isolate archives under `eval_archive/` (lossless IEEE-754 float64 for bacteria and HIV-1; six-decimal upstream probabilities for yeast neural arms), ground-truth labels, cluster assignments, non-empty outer-fold indices, and split manifests (zero external host paths). It fails with a non-zero exit code on any missing archive, empty/undersized partition, wrong fold count, cross-fold overlap, simultaneous endpoint omission, unequal paired scored ID set, parent-observation mismatch on TB all-52 holdout subsets, unchecked archive performance macro, or numerical disagreement with `paper/numbers.tex`. It recomputes:
- All seven cohorts (macro-Brier, AUROC, F1 at $p \ge 0.5$, 10-bin ECE, separate model coverage vs shared-call eligibility, abstentions, clustered sensitivity/specificity, FN/FP, LODO Brier range, external multi-threshold $0.3/0.5/0.7$ and 12-drug excl.-tobramycin sensitivity, and 20,000-replicate paired cluster-bootstrap 95% CIs);
- The $2\times 3$ external cross-study transportability matrix (native 13D vs shared 4D $\times$ pooled / equal-5-study / equal-4-multi-cluster over 20,000 shared-cluster draws across all 47 clusters), exact CORP/PAV calibration--discrimination decomposition ($\Delta\mathrm{BS} = \Delta\mathrm{MCB} - \Delta\mathrm{DSC}$), distant `Mash > 0.005` stratum, and direct-binary / single-agent label-source sensitivities;
- Complete inventory of all 24 retrospective matched circuit-minus-graph contrasts (pointwise 95% and primary $K=24$ Bonferroni intervals, Kumar 6-drug vs exploratory 7-drug sensitivity, LOO ranges, all 7 archived 3-seed checks, and cefoxitin shares);
- $2\times 2$ factorial deductive-reasoning contrasts across *M. tuberculosis*, *P. aeruginosa*, and *S. aureus* alongside zero-label TB bedaquiline/clofazimine AUROC CIs (`tb_zeroshot_bdq_eval.json.gz`);
- Historical *M. tuberculosis* WHO v2.0 common-call comparisons (strictly on called isolates), HIV-1 24-drug and 23-drug (excl. cabotegravir) sensitivity, 8 Mash distance strata, and binary catalogue coding sensitivity tables.

### 3. Rebuild all LaTeX macros, generated tables, publication figures, and manuscripts

```bash
uv run python3 scripts/build_fig1_architecture.py
uv run python3 scripts/build_numbers_and_figures.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
(cd paper && pdflatex supplement && pdflatex supplement)
```

## Portable Verification vs Host-Specific Training Boundary

- **Offline clean-checkout replay (zero external files or PyTorch required):** all four pure-NumPy test modules (`tests/test_outer_evaluation.py`, `tests/test_causamr_circuit.py`, `tests/test_owl_compiler.py`, `tests/test_archive_schema_and_semantics.py`), independent pure-OWL compilation on synthetic fixtures (`causamr/owl_circuit_compiler.py`), portable synthetic archive export (`causamr/archive_export.py`), full archive + transportability + CORP/PAV verification (`scripts/verify_evaluation_archive.py`), all publication figure/table/macro rebuilds (`scripts/build_*.py`), and both PDF builds (`paper/main.pdf`, `paper/supplement.pdf`).
- **Named summary-only sources outside per-isolate probability archives:** (i) ROBOT ELK/HermiT/SPARQL/profile logs, compiler audit, and 316-entry proof ledger (`ontology/robot_reports/`, `results/r5_owl_compiler_audit.json`, `results/r5_owl_proof_ledger.json`), (ii) PyTorch fixed-weight circuit swaps and TB 417-isolate full-input recomputation, (iii) pure-NumPy vs PyTorch float64 parity checks, (iv) TB 16-drug L2 logistic, TB 16-drug macro zero-label summary, and Saudi training-prevalence baseline, (v) live Sierra returned-only validation and Rhee 2010 PI cutoff audit (`results/r5_sierra_hivdb98_validation.json`, `eval_archive/sierra_hivdb98_pattern_scores.json.gz`), and (vi) pre-archive upstream AST reconciliation (`results/r3b_remediation_audit.json`, `results/r5_external_label_reconciliation.json`).
- **Host-specific compute scripts & upstream retrieval provenance:** scripts under `scripts/run_*.py` document the exact ORIX/IBEX GPU model training, raw genome calling (AMRFinderPlus 4.2.7 / CARD RGI 6.0.8 / ResFinder), and full SIO/ARO ROBOT+HermiT reasoning runs; they require host compute, upstream downloads, and external workspace modules (for example, `predict_saudi_clinical_callers.py` imported by `scripts/run_r4_blinded_external_orix.py` is a host-workspace caller wrapper not bundled in the offline score-replay release). Upstream ontology and dataset retrieval references for the SHA-256-hashed inputs in `results/r5_owl_compiler_audit.json`:
  - **SIO v1.64** (`sio-release.owl`, modified `2026-12-23`, SHA-256 `b06eed118ff809099c1e3772f6b83958264d031a496619f62bf0b0b0b9f6ffce`): versioned IRI `http://semanticscience.org/ontology/sio/v1.64/sio-release.owl` (`https://github.com/MaastrichtU-IDS/semanticscience`).
  - **CARD ARO** (`aro.owl`, OBO date `12:08:2026 11:14`, SHA-256 `0207b9156898d011cff6397a1cf5b0e178ce7806222c73de875b57a0d0e6b6fc`; upstream header `versionIRI` is null): CARD ontology release bundle at `https://card.mcmaster.ca/download` (ontology IRI `http://purl.obolibrary.org/obo/antibiotic_resistance.owl`).
  - **Local mechanistic ontology** (`ontology/nelly-amr-sio-mechanistic.ofn`, SHA-256 `f0b032fda22a3cd6055632f4d9e0e5e02dae36678ca778f6fc1fcadf3d905f7c`): shipped directly in this repository.
  - **Genomic & AST datasets:** BV-BRC (`https://www.bv-brc.org/`, BioProjects `PRJEB59751`, `PRJNA633996`, `PRJNA1050907`, `PRJEB24782`, `PRJNA819273`, PMID `35756053`), CRyPTIC v3.4.1 (`https://doi.org/10.5281/zenodo.15679730`), WHO TB `tbdb` `who_v3` (`https://github.com/jodyphelan/tbdb.git`, commit `52745ee7`, 2026-11-14), Stanford HIVDB (`https://hivdb.stanford.edu/pages/geno-rx-datasets.html`, Sierra `HIVDB_9.8`), 1,002 Yeast (`http://1002genomes.u-strasbg.fr/`), and FungAMR (`https://github.com/Landrylab/FungAMR`).

## Scope and Limitations

- The biophysical circuit is implemented and evaluated in three bacterial pathogens (*S. aureus*, *M. tuberculosis*, and *P. aeruginosa*); HIV-1 and *S. cerevisiae* (high liquid growth control) evaluate the mechanistic KG without a circuit.
- The additive circuit skip $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ has a positive slope in $\Delta_{\mathrm{do},d}$, whereas the nonlinear decoder $f_{\mathrm{dec}}$ reads $\mathbf{z}_{\mathrm{do},d}$ through unrestricted weights.
- Both *M. tuberculosis* neural arms use a dated WHO third-edition snapshot (`tbdb` `who_v3`, commit `52745ee7`, 2026-11-14) for rare-variant retention, locus links, and weighted catalogue grades with unknown extent of shared CRyPTIC source data; official CRyPTIC `PREDICTIONS.parquet` provides historical WHO v2.0 calls (2023 cutoff), while an allele-exact WHO v3 clinical comparator requires raw HGVS/VCF calling outside the coordinate-tokenized pack.
- External *S. aureus* predictions (`eval_archive/blinded_external_predictions_locked.json.gz`) were SHA-256-locked locally before the recorded label retrieval; no third-party public timestamp predated retrieval.

## License and Citation

Released under the MIT License (`LICENSE`). Machine-readable citation metadata are provided in `CITATION.cff` (v1.3.0).
