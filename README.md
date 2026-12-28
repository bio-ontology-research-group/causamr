# CausAMR

**Predicting drug resistance with an ontology-grounded causal knowledge graph**

CausAMR grounds atomic antimicrobial resistance (AMR) assertions in the Semanticscience Integrated Ontology (SIO) and Antibiotic Resistance Ontology (ARO), classifies the merged ontology offline with ELK via ROBOT (with HermiT checking OWL 2 DL consistency on the SIO STAR module plus local axioms, excluding ARO), and compiles a pure-OWL biophysical structural causal circuit alongside a static mechanistic knowledge graph (KG) in *Staphylococcus aureus*, *Mycobacterium tuberculosis*, and *Pseudomonas aeruginosa* (alongside KG-only HIV-1 and *Saccharomyces cerevisiae* high-growth controls). Release v1.2.0 adds a pre-registered blinded 5-site external *S. aureus* cohort ($n=1{,}312$), true assertion-preserving deductive-reasoning controls across all three bacterial pathogens, live Stanford Sierra `HIVDB_9.8` validation (32,313/32,313 exact score matches), unified clinical evaluation (Brier, ECE, coverage, clustered sensitivity/specificity, FN/FP, LODO), portable lossless archive writers (`causamr/archive_export.py`), and semantic-preservation unit tests.

## Semantics and Architecture

1. **Proof-carrying offline ontology compilation (`causamr/build_sio_owl_kb.py`, `ontology/`)**: Local entity classes (128 gene-prefixed product/determinant classes: 62 SIO protein `SIO_010043`, 30 SIO enzyme `SIO_010343`, 34 ARO, 2 local; zero direct SIO gene parents) and separate SIO biological-process classes are classified offline with ELK (merged ontology outside the OWL 2 EL profile; 8.95 s reasoning after 5.00 s merge) and checked with HermiT on the SIO STAR module (24 seed terms) plus local axioms (118.17 s reasoning; 121.14 s extract--merge--reason block; 0 SPARQL `owl:Nothing` unsatisfiable classes on both ELK and HermiT). Four of six declared property chains deduce 146 compiled gene-to-drug roles (Chains 1--4) alongside 170 direct one-step existential assertions (bit-exact pure-OWL reconstruction verified against shipped circuits; 4 equivalent OWL rewrites invariant; 5/5 broken-entailment, sign-flip, and contradiction probes detected). Verbatim ROBOT ELK/HermiT logs, SPARQL outputs, STAR seed signature, and profile reports live under `ontology/robot_reports/`.
2. **Differentiable biophysical circuit (`causamr/do_intervention.py`)**: Evaluates intracellular drug efficacy under genomic interventions $\mathrm{do}(V)$ in *S. aureus*, *M. tuberculosis*, and *P. aeruginosa*. Selected efficacy parameters are bounded via sigmoids and entity weights and kinetic scales are strictly positive via softplus, guaranteeing directional monotonicity of $\Delta_{\mathrm{do},d}(V)$ for every real parameter vector. Includes an exact pure-NumPy float64 twin (`forward_do_circuit_numpy_fp64`).
3. **Mechanistic cross-attention predictor (`causamr/model.py`, `causamr/kg_prior.py`, `causamr/numpy_fp64.py`)**: Combines typed KG channels (optional 2-layer R-GCN), 4-head drug-conditioned cross-attention (producing head-averaged $\bar{\phi}_d$), direct bypasses for the signed curated skip $s_{\mathrm{cur}}(\phi)$ and linear raw-event residual $r_{\mathrm{raw}}(V)$, and the biophysical circuit $\mathbf{z}_{\mathrm{do}} \in \mathbb{R}^6$ (positive additive slope $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ alongside unrestricted decoder weights $f_{\mathrm{dec}}$ reading $\mathbf{z}_{\mathrm{do},d}$).

## Supported Operations and Quick Verification

### Install (lightweight verification & pure-NumPy inference, no PyTorch required)

```bash
uv pip install -e ".[dev]"
```

For model training on CPU/GPU, install with the optional PyTorch extra:

```bash
uv pip install -e ".[train,dev]"
```

### 1. Run the three PyTorch-free unit test modules

```bash
uv run --extra dev pytest -q \
  tests/test_outer_evaluation.py \
  tests/test_causamr_circuit.py \
  tests/test_archive_schema_and_semantics.py
```

(`tests/test_mechanistic.py` exercises PyTorch model layers and requires the optional `train` extra.)

### 2. Independently verify all evaluation panels, 24 retrospective + blinded contrasts, assertion-preserving deduction, clinical metrics, split guards, and LaTeX macros

```bash
uv run python3 scripts/verify_evaluation_archive.py \
  --out-json results/archive_verified_metrics.json
```

This script reads only local compressed per-isolate archives under `eval_archive/` (lossless IEEE-754 float64 for bacteria and HIV-1; six-decimal upstream probabilities for yeast neural arms from `scripts/run_r2_yeast_fold_internal.py`), ground-truth labels, cluster assignments, non-empty outer-fold indices, and split manifests (zero external cluster paths). It fails with a non-zero exit code on any missing archive, empty partition, wrong fold count, cross-fold overlap, unequal paired scored ID set, mismatched TB all-52 subset derivation, or numerical disagreement with checked archive-derived macros in `paper/numbers.tex`. It recomputes:
- All retrospective and blinded 5-site external evaluation panels (macro-Brier, AUROC, F1 at $p \ge 0.5$, 10-bin ECE, coverage, abstentions, clustered sensitivity/specificity, FN/FP, LODO Brier range, and 20,000-replicate paired cluster-bootstrap 95% CIs);
- Complete inventory of all 24 retrospective matched circuit-minus-graph contrasts (pointwise 95% and simultaneous Bonferroni $K=18$ and $K=24$ intervals, LOO ranges, all 7 archived 3-seed checks, and cefoxitin shares) plus pre-registered blinded 5-site contrasts (per-site, DerSimonian--Laird random-effects cross-site pooling, distant `Mash > 0.005` stratum, LOSO);
- True assertion-preserving deductive-reasoning contrasts across *M. tuberculosis*, *P. aeruginosa*, and *S. aureus* alongside legacy tagged-edge/role-table ablations;
- Historical *M. tuberculosis* WHO v2.0 common-call comparisons (plus `tbdb` `who_v3` provenance metadata), HIV-1 24-drug and 23-drug (excl. cabotegravir) sensitivity, 8 Mash distance strata, and binary catalogue coding sensitivity tables (including 12-drug *S. aureus* vs CARD and blinded external);
- Hardened zero-overlap split, fold-count, ID-inventory, and TB all-52 derivation audits.

### 3. Rebuild all LaTeX macros, generated tables, publication figures, and manuscripts

```bash
uv run python3 scripts/build_fig1_architecture.py
uv run python3 scripts/build_numbers_and_figures.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
(cd paper && pdflatex supplement && pdflatex supplement)
```

## Portable Verification vs Host-Specific Training Boundary

- **Portable verification (runs standalone with zero external files or PyTorch):** all three pure-NumPy test modules (`tests/test_outer_evaluation.py`, `tests/test_causamr_circuit.py`, `tests/test_archive_schema_and_semantics.py`), portable lossless archive writers (`causamr/archive_export.py`), full archive verification (`scripts/verify_evaluation_archive.py`), all publication figure/table/macro rebuilds (`scripts/build_*.py`), and both PDF builds (`paper/main.pdf`, `paper/supplement.pdf`).
- **Summary-only items outside the per-isolate probability archives:** (i) ROBOT ELK/HermiT/SPARQL/profile logs and proof audit (`ontology/robot_reports/`, `results/r4_owl_proof_audit.json`), (ii) PyTorch fixed-weight within-model circuit swaps and TB 417-isolate full-input recomputation, (iii) pure-NumPy vs PyTorch float64 parity checks, (iv) TB 16-drug L2 logistic, TB zero-label circuit AUROC, and Saudi training-prevalence baseline, (v) live Stanford Sierra GraphQL `HIVDB_9.8` validation (`results/r4_sierra_hivdb98_validation.json`), and (vi) pre-archive upstream raw AST counts (`results/r3b_remediation_audit.json`).
- **Host-specific training scripts:** scripts under `scripts/run_*.py` document the exact ORIX/IBEX training, blinded-feature extraction, and audit runs from raw assemblies and external datasets.

## Scope and Limitations

- The biophysical circuit is implemented and evaluated in three bacterial pathogens (*S. aureus*, *M. tuberculosis*, and *P. aeruginosa*); HIV-1 and *S. cerevisiae* (high liquid growth control) evaluate the mechanistic KG without a circuit.
- The additive circuit skip $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ has a positive slope in $\Delta_{\mathrm{do},d}$ (with $\Delta_{\mathrm{do},d}$ strictly monotone in individual kinetic mechanisms), whereas the nonlinear decoder $f_{\mathrm{dec}}$ reads $\mathbf{z}_{\mathrm{do},d}$ through unrestricted weights.
- Both *M. tuberculosis* neural arms use a dated WHO third-edition snapshot (`tbdb` `who_v3`, commit `52745ee7`, dated 2026-11-14) for rare-variant retention with expected CRyPTIC overlap; official CRyPTIC `PREDICTIONS.parquet` provides historical WHO v2.0 calls (2023 cutoff), while an allele-exact WHO v3 clinical comparator requires raw HGVS/VCF calling outside the coordinate-tokenized pack.

## License and Citation

Released under the MIT License (`LICENSE`). Machine-readable citation metadata are provided in `CITATION.cff` (v1.2.0).
