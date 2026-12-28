# CausAMR

**Predicting drug resistance with an ontology-grounded causal knowledge graph**

CausAMR grounds atomic antimicrobial resistance (AMR) assertions in the Semanticscience Integrated Ontology (SIO) and Antibiotic Resistance Ontology (ARO), classifies the merged ontology offline with ELK via ROBOT (with HermiT checking OWL 2 DL consistency on the SIO STAR module plus local axioms, excluding ARO), and pairs a static mechanistic knowledge graph (KG) with a differentiable biophysical circuit in *Staphylococcus aureus*, *Mycobacterium tuberculosis*, and *Pseudomonas aeruginosa* (alongside KG-only HIV-1 and *Saccharomyces cerevisiae* controls), pure-NumPy float64 model export, and a per-isolate evaluation archive (lossless IEEE-754 float64 for bacteria and HIV-1; six-decimal upstream neural probabilities for yeast).

## Semantics and Architecture

1. **Offline ontology compilation (`causamr/build_sio_owl_kb.py`, `ontology/`)**: Atomic AMR assertions (efflux pump subunits, repressors, activators, porins, prodrug bioactivators, chromosomal and acquired inactivators, molecular targets, and target bypasses) are grounded in SIO and ARO, classified offline with ELK via ROBOT (merged ontology outside the OWL 2 EL profile), and checked for OWL 2 DL consistency on the SIO STAR module plus local axioms with HermiT. Verbatim ROBOT ELK logs, OWL 2 EL profile validation reports, `robot_report_mechanistic.tsv`, and asserted OWL Functional Syntax live under `ontology/`.
2. **Differentiable biophysical circuit (`causamr/do_intervention.py`)**: Evaluates intracellular drug efficacy under genomic interventions $\mathrm{do}(V)$ in *S. aureus*, *M. tuberculosis*, and *P. aeruginosa*, combining curated multi-subunit efflux and chromosomal-inactivator AND-gates with compiled per-drug role tables. Selected efficacy parameters are bounded via sigmoids and entity weights and kinetic scales are sign-constrained positive via softplus. Includes an exact pure-NumPy float64 twin (`forward_do_circuit_numpy_fp64`) requiring zero PyTorch runtime dependencies.
3. **Mechanistic cross-attention predictor (`causamr/model.py`, `causamr/kg_prior.py`, `causamr/numpy_fp64.py`)**: Combines typed KG channels (optional 2-layer R-GCN), 4-head drug-conditioned cross-attention with pairwise compatibility features $\phi \in \mathbb{R}^{10}$, auxiliary logit terms (curated skip $s_{\mathrm{cur}}$ and linear raw event residual $r_{\mathrm{raw}}$), and the biophysical circuit output $\mathbf{z}_{\mathrm{do}} \in \mathbb{R}^6$ (positive additive slope $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ alongside unrestricted decoder weights $f_{\mathrm{dec}}$ reading $\mathbf{z}_{\mathrm{do},d}$).

## Supported Operations and Quick Verification

### Install (lightweight verification & pure-NumPy inference, no PyTorch required)

```bash
uv pip install -e ".[dev]"
```

For model training on CPU/GPU, install with the optional PyTorch extra:

```bash
uv pip install -e ".[train,dev]"
```

### 1. Run the two PyTorch-free pure-NumPy unit test modules

```bash
uv run --extra dev pytest -q tests/test_outer_evaluation.py tests/test_causamr_circuit.py
```

(`tests/test_mechanistic.py` exercises PyTorch model layers and requires the optional `train` extra.)

### 2. Independently verify all 21 evaluation panels, 18 matched contrasts, 9 zero-overlap split audits, and LaTeX macro agreement from the per-isolate archive

```bash
uv run python3 scripts/verify_evaluation_archive.py --out-json results/archive_verified_metrics.json
```

This script reads only the local compressed per-isolate predictions (lossless IEEE-754 float64 for bacteria and HIV-1; six-decimal upstream probabilities for yeast neural arms from `scripts/run_r2_yeast_fold_internal.py`), ground-truth labels, cluster assignments, outer-fold indices (`fold_of`/`fold_of_idx`), and pseudonymized SHA-256 split manifests (`split_manifest`, including both *S. aureus* ablation blocks linked to their verified parent manifests) in `eval_archive/` (zero external cluster paths). It fails with a non-zero exit code on any missing archive, missing fold assignment or manifest, cross-fold split overlap, unequal paired scored ID set, missing macro, or numerical disagreement with `paper/numbers.tex`. It recomputes:
- All 21 evaluation panels across all five cohorts (macro-Brier, AUROC, F1 at $p \ge 0.5$, 10-bin ECE, exact paired scored-ID counts, and 20,000-replicate paired cluster-bootstrap 95% CIs using strict per-draw estimable-endpoint denominators);
- All 18 matched circuit-minus-graph-only contrasts with pointwise 95% and simultaneous Bonferroni-adjusted ($K=18$) CIs, leave-one-cluster-out ranges, per-seed stability, and cefoxitin shares;
- All 8 *S. aureus* Mash distance strata and all 5 binary catalogue coding sensitivity tables ($\{0,1\}$, $\{0.05,0.95\}$, $\{0.10,0.90\}$);
- *P. aeruginosa* paired zero-label AUROC CI, *M. tuberculosis* 32/30/25-case bedaquiline and 33-case clofazimine held-out epistasis contrasts (including L2 logistic regression at $C=0.5$ and WHO v2.0), and tagged-edge / emptied-role-table retraining ablations in *S. aureus* and *P. aeruginosa*;
- 9 standalone zero-overlap split, outer-fold, and parent-manifest audits across all cohorts and ablations.

### 3. Rebuild all LaTeX macros, tables, publication figures, and manuscripts

```bash
uv run python3 scripts/build_fig1_architecture.py
uv run python3 scripts/build_numbers_and_figures.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
(cd paper && pdflatex supplement && pdflatex supplement)
```

## Portable Verification vs Host-Specific Training Boundary

- **Portable verification (runs standalone in this repository with zero external files or PyTorch):** the two pure-NumPy unit test modules (`tests/test_outer_evaluation.py`, `tests/test_causamr_circuit.py`), all 21 evaluation panels, 18 matched contrasts, 8 distance strata, 5 coding sensitivity tables, 9 split/manifest audits, strict `paper/numbers.tex` macro cross-checks (`scripts/verify_evaluation_archive.py`), all publication figure/table/macro rebuilds (`scripts/build_*.py`), and both PDF builds (`paper/main.pdf`, `paper/supplement.pdf`).
- **Summary-only items outside the per-isolate probability archive:** (i) ROBOT ELK/HermiT/profile/report logs (`ontology/robot_reports/`), (ii) PyTorch fixed-weight within-model circuit swaps (*P. aeruginosa* $n=50$, Saudi *S. aureus* $n=40$--398, *M. tuberculosis* $n=417$ training backgrounds, synthetic probes), (iii) pure-NumPy vs PyTorch float64 parity checks (20 Saudi assemblies), (iv) TB 16-drug L2 logistic (Brier 0.04300, AUROC 0.9055), TB zero-label circuit AUROC (0.7133), and Saudi training-prevalence baseline (0.26270/0.30121), and (v) pre-archive upstream raw AST counts and `HIVDB_latest.xml` structural rule counts (`results/r3b_remediation_audit.json`).
- **Host-specific training scripts:** scripts under `scripts/run_*.py` document the exact ORIX cluster training and upstream audit runs from raw FASTA assemblies and external public datasets (BV-BRC, CRyPTIC, Stanford HIVDB, 1,002 Yeast, FungAMR, ENA `PRJEB59751`); those scripts require external genomic data packs and the optional `torch` extra.

## Repository Contents

- `causamr/`: Core Python package (ontology builder, KG prior compiler, biophysical intervention circuit, cross-attention model, pure-NumPy float64 exporter, and cohort benchmark runners).
- `ontology/`: Local asserted OWL Functional Syntax (`nelly-amr-sio-mechanistic.ofn`), compiled circuit specification (`causal-circuit-spec-sio.json`), and verbatim ROBOT ELK reasoner, OWL 2 EL profile validation, and `robot_report_mechanistic.tsv` reports (`ontology/robot_reports/`).
- `eval_archive/`: Gzipped per-isolate evaluation archive (lossless IEEE-754 float64 for bacteria and HIV-1; six-decimal upstream neural probabilities for yeast) covering all five cohorts plus tagged-edge/role-table ablations, split manifests, and complete 93-endpoint dictionary (`endpoint_dictionary.tsv`).
- `results/`: Portable verifier output (`archive_verified_metrics.json`) and audited summary JSONs consumed by figure and macro generators.
- `scripts/`: Portable local verifier, figure/macro builders, and ORIX training/audit provenance scripts.
- `tests/`: Standalone pure-NumPy unit tests covering outer evaluation guards and biophysical circuit invariants.
- `paper/` and `figures/`: ISMB/ECCB 2027 manuscript (`oxford-scimed.bst`), supplementary information, BibTeX references, and publication figures.

## Scope and Limitations

- The biophysical causal circuit is implemented and evaluated in three bacterial pathogens (*S. aureus*, *M. tuberculosis*, and *P. aeruginosa*); HIV-1 and *S. cerevisiae* evaluate the mechanistic knowledge graph without a biophysical circuit.
- Both public and Saudi *S. aureus* evaluations are retrospective and genomically correlated with public training lineages; prospective external validation on untouched distant cohorts remains essential before clinical use.
- Tagged-edge and emptied-role-table ablations in *S. aureus* and *P. aeruginosa* remove direct existential assertions together with compiled per-drug role tables; assertion-preserving deductive-reasoning isolation remains future work.
- The additive circuit term $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ has a positive slope in $\Delta_{\mathrm{do},d}$, whereas the nonlinear decoder $f_{\mathrm{dec}}$ also reads $\mathbf{z}_{\mathrm{do},d}$ through unrestricted weights.

## License and Citation

Released under the MIT License (`LICENSE`). Machine-readable citation metadata are provided in `CITATION.cff` (v1.1.1).
