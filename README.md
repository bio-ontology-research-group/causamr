# CausAMR

**Predicting drug resistance with an ontology-grounded causal knowledge graph**

CausAMR pairs an offline-compiled OWL 2 EL mechanistic knowledge graph (grounded in the Semanticscience Integrated Ontology [SIO] and the Antibiotic Resistance Ontology [ARO]) with a differentiable monotone biophysical structural causal circuit for bacterial antimicrobial resistance (AMR) prediction, alongside pure-NumPy float64 model export and a self-contained evaluation archive across five cohorts.

## Semantics and Architecture

1. **Offline ontology compilation (`causamr/build_sio_owl_kb.py`, `ontology/`)**: Atomic AMR molecular assertions (efflux pump subunits, repressors, activators, porins, prodrug bioactivators, chromosomal and acquired inactivators, molecular targets, and target bypasses) are grounded in SIO and ARO, classified offline with ELK via ROBOT, and verified for OWL 2 DL consistency on the SIO STAR module plus local axioms with HermiT. Exact ROBOT ELK logs, OWL 2 EL profile validation reports, and asserted OWL Functional Syntax live under `ontology/`.
2. **Differentiable biophysical circuit (`causamr/do_intervention.py`)**: Evaluates intracellular drug efficacy under genomic interventions $\mathrm{do}(V)$ in *Staphylococcus aureus*, *Mycobacterium tuberculosis*, and *Pseudomonas aeruginosa*, combining curated multi-subunit efflux and chromosomal-inactivator AND-gates with ELK-classified per-drug role tables. Includes an exact pure-NumPy float64 twin (`forward_do_circuit_numpy_fp64`) requiring zero PyTorch runtime dependencies.
3. **Mechanistic cross-attention predictor (`causamr/model.py`, `causamr/kg_prior.py`, `causamr/numpy_fp64.py`)**: Combines typed KG channels (optional 2-layer R-GCN), 4-head drug-conditioned cross-attention with pairwise compatibility features $\phi \in \mathbb{R}^{10}$, auxiliary logit terms (curated skip $s_{\mathrm{cur}}$ and linear raw event residual $r_{\mathrm{raw}}$), and the biophysical circuit output $\mathbf{z}_{\mathrm{do}} \in \mathbb{R}^6$.

## Supported Operations and Quick Verification

### Install (lightweight verification & inference, no PyTorch required)

```bash
uv pip install -e ".[dev]"
```

For model training on CPU/GPU, install with the optional PyTorch extra:

```bash
uv pip install -e ".[train,dev]"
```

### 1. Run standalone unit tests (pure NumPy + outer evaluation invariants)

```bash
uv run --with pytest pytest -q tests/test_outer_evaluation.py tests/test_causamr_circuit.py
```

### 2. Independently verify all five-cohort metrics and 20,000-replicate cluster-bootstrap intervals from raw per-isolate predictions

```bash
uv run --with numpy --with scikit-learn python3 scripts/verify_evaluation_archive.py
```

This script reads only the local compressed per-isolate predictions, binary ground-truth labels, and cluster assignments in `eval_archive/` (zero external cluster paths) and recomputes macro-Brier scores, AUROC, F1, ECE, exact paired scored-ID counts, 20,000-replicate paired cluster-bootstrap 95% confidence intervals, TB held-out double-mutant epistasis contrasts, and asserted-only vs ELK-inferred ablations in *P. aeruginosa* and *S. aureus*.

### 3. Rebuild all LaTeX macros, publication figures, and manuscripts

```bash
uv run --with matplotlib python3 scripts/build_fig1_architecture.py
uv run --with matplotlib --with numpy python3 scripts/build_numbers_and_figures.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
(cd paper && pdflatex supplement && pdflatex supplement)
```

## Repository Contents

- `causamr/`: Core Python package (ontology builder, KG prior compiler, biophysical intervention circuit, cross-attention model, pure-NumPy float64 exporter, and cohort benchmark runners).
- `ontology/`: Local asserted OWL Functional Syntax (`nelly-amr-sio-mechanistic.ofn`), compiled circuit specification (`causal-circuit-spec-sio.json`), and verbatim ROBOT ELK reasoner and OWL 2 EL profile validation reports (`ontology/robot_reports/`).
- `eval_archive/`: Compact gzipped raw per-isolate evaluation archive covering all five cohorts (public and Saudi *S. aureus*, *M. tuberculosis* CRyPTIC, *P. aeruginosa* BV-BRC, HIV-1 Stanford HIVDB, and strictly fold-internal *S. cerevisiae* 1002Y/FungAMR) plus asserted-only vs ELK-inferred ablations and complete per-endpoint dictionary (`endpoint_dictionary.tsv`).
- `results/`: Audited benchmark summary JSONs consumed by figure and macro generators.
- `scripts/`: Portable local verifier, figure/macro builders, and ORIX training/audit provenance scripts.
- `tests/`: Standalone unit tests covering outer evaluation guards and pure-NumPy biophysical circuit invariants.
- `paper/` and `figures/`: ISMB/ECCB 2027 manuscript, supplementary information, BibTeX references, and publication figures.

## Scope and Limitations

- The biophysical causal circuit is implemented and evaluated in three bacterial pathogens (*S. aureus*, *M. tuberculosis*, and *P. aeruginosa*); HIV-1 and *S. cerevisiae* evaluate the mechanistic knowledge graph without a biophysical circuit.
- Both public and Saudi *S. aureus* evaluations are retrospective and geographically/genomically correlated with public training lineages; prospective external validation on untouched distant cohorts remains essential before clinical use.
- Monotonicity with respect to $\Delta_{\mathrm{do},d}$ is guaranteed along the additive $\mathrm{softplus}(w_{\mathrm{do},d})\,\Delta_{\mathrm{do},d}$ path, whereas the nonlinear decoder $f_{\mathrm{dec}}$ also reads $\mathbf{z}_{\mathrm{do},d}$ through unrestricted weights.
- Full end-to-end model retraining from raw FASTA assemblies and BV-BRC/CRyPTIC packs requires external genomic input files (public accessions cited in `paper/main.tex`) and the optional `torch` extra.

## License and Citation

Released under the MIT License (`LICENSE`). Machine-readable citation metadata are provided in `CITATION.cff`.
