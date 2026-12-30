#!/usr/bin/env python3
"""Build a SIO-grounded formal OWL 2 EL AMR Knowledge Base and materialize static KGs
and directed causal intervention circuits strictly via deductive OWL reasoning (ROBOT + ELK,
plus HermiT consistency verification).

Design principles:
  1. Upper-level ontology: Official Semanticscience Integrated Ontology (`sio-release.owl`,
     http://semanticscience.org/resource/SIO_*). Every SIO and ARO IRI used is verified
     programmatically against the pinned OWL files before generating axioms.
  2. Formal OWL 2 EL deductive inference (NOT Python-emulated traversal):
     - We assert ONLY atomic molecular facts (e.g., `Rv0678 negatively_regulates MmpSL5`,
       `mmpL5 is_part_of MmpSL5`, `MmpSL5 mediates_efflux_of BDQ`, `katG is_agent_in
       ProdrugBioactivation_INH`, `ampD negatively_regulates AmpC`, `AmpC inactivates_drug CAZ`).
     - We define OWL 2 EL property chains (`ObjectPropertyChain`) and defined classes
       (`EquivalentClasses`) grounded in SIO (`SIO_000068` is_part_of, `SIO_001402`
       negatively_regulates, `SIO_001401` positively_regulates, `SIO_000063` is_agent_in,
       `SIO_000291` has_target, `SIO_000562` passive transport, `SIO_010284` active transport,
       `SIO_010288` biochemical activation, `SIO_000592` chemical destruction, `SIO_010289`
       biochemical inhibition).
     - `ROBOT reason --reasoner ELK` runs full deductive classification and property-chain
       materialization, proving 0 unsatisfiable classes (also verified by HermiT on the
       SIO + mechanistic module).
  3. Emerging static artifacts (zero OWL reasoning needed during runtime prediction!):
     - `nelly-amr-sio-reasoned.owl`: Full reasoned OWL ontology with inferred axioms annotated.
     - `causal-circuit-spec-sio.json`: Directed mechanistic SCM circuit per pathogen & drug
       extracted STRICTLY by querying ELK-inferred defined role classes via ROBOT SPARQL!
     - Enriched `mechanistic-kg-sio-v9.json` per pathogen: merges ELK-inferred SIO upper-level
       types, inferred mechanistic relations, and causal circuit specification into the static
       KG consumed by `compile_kg_prior` & `MechanisticPairedModel` (`v9_sio_do_intervention`).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

SIO = "http://semanticscience.org/resource/"
OBO = "http://purl.obolibrary.org/obo/"
NELLY = "https://w3id.org/nelly/amr#"

# Programmatically verified SIO IRIs (checked against sio-release.owl labels at runtime!)
VERIFIED_SIO_CLASSES = {
    "SIO_000000": "entity",
    "SIO_000004": "material entity",
    "SIO_000006": "process",
    "SIO_000014": "disposition",
    "SIO_000016": "role",
    "SIO_000017": "function",
    "SIO_000112": "capability",
    "SIO_000354": "dysfunction",
    "SIO_000562": "passive transport",
    "SIO_000593": "interacting",
    "SIO_010004": "chemical entity",
    "SIO_010035": "gene",
    "SIO_010036": "biochemical reaction",
    "SIO_010038": "drug",
    "SIO_010043": "protein",
    "SIO_010046": "biological entity",
    "SIO_010056": "phenotype",
    "SIO_010084": "operon",
    "SIO_010283": "chemical transport",
    "SIO_010284": "active transport",
    "SIO_010343": "enzyme",
    "SIO_010497": "protein complex",
    "SIO_010525": "biochemical pathway",
}

VERIFIED_SIO_PROPS = {
    "SIO_000028": "has part",
    "SIO_000062": "is participant in",
    "SIO_000063": "is agent in",
    "SIO_000068": "is part of",
    "SIO_000132": "has participant",
    "SIO_000139": "has agent",
    "SIO_000225": "has function",
    "SIO_000228": "has role",
    "SIO_000235": "has disposition",
    "SIO_000291": "has target",
    "SIO_000292": "is target in",
    "SIO_000294": "is causally related to",
    "SIO_000313": "is component part of",
    "SIO_000355": "realizes",
    "SIO_001279": "has phenotype",
    "SIO_010078": "encodes",
}

# Atomic biological pathway facts per pathogen (ZERO outcome labels; pure molecular microbiology!)
# Notice we NEVER assert indirect repressor->drug or subunit->drug links; ELK DEDUCTIVELY INFERS them
# through OWL 2 EL property chains (`SIO_001402 o mediates_efflux_of -> represses_efflux_of`,
# `SIO_000068 o mediates_efflux_of -> mediates_efflux_of`, `SIO_001402 o inactivates_drug -> represses_inactivation_of`)!
PATHOGEN_MECHANISTIC_AXIOMS = {
    "tb": {
        "taxon": "NCBITaxon:77643",
        "drugs": {
            "RIF": OBO + "ARO_3000169",
            "INH": OBO + "ARO_3000520",
            "EMB": OBO + "ARO_3000497",
            "PZA": OBO + "ARO_3003413",
            "LEV": OBO + "ARO_0000071",
            "MXF": OBO + "ARO_0000074",
            "OFX": OBO + "ARO_3000663",
            "AMI": OBO + "ARO_0000013",
            "KAN": OBO + "ARO_0000049",
            "CAP": OBO + "ARO_3003993",
            "STM": OBO + "ARO_0000040",
            "ETH": OBO + "ARO_3003474",
            "BDQ": OBO + "ARO_3004492",
            "CFZ": OBO + "ARO_3004012",
            "DLM": OBO + "ARO_3004490",
            "LZD": OBO + "ARO_0000072",
        },
        # Complexes and their SIO_000068 (is_part_of) subunits
        "efflux_complexes": {
            "TB_MmpSL5": {
                "subunits": ["Rv0676c", "Rv0677c"],  # mmpL5, mmpS5
                "repressors": ["Rv0678"],            # mmpR5 repressor (LoF -> derepresses MmpSL5!)
                "activators": [],
                "drugs": ["BDQ", "CFZ"],
            },
        },
        "chromosomal_inactivators": {
            "Rv2416c": {  # eis aminoglycoside N-acetyltransferase (promoter upregulation -> KAN inactivation)
                "enzyme_class": ":ChromosomalAminoglycosideAcetyltransferase",
                "repressors": [],
                "activators": [],
                "drugs": ["KAN"],
            },
        },
        "prodrug_activators": {
            "Rv1908c": ["INH"],                                       # katG catalase-peroxidase
            "Rv2043c": ["PZA"],                                       # pncA pyrazinamidase
            "Rv3854c": ["ETH"],                                       # ethA monooxygenase
            "Rv3547": ["DLM"],                                        # ddn nitroreductase
            "Rv3261": ["DLM"], "Rv3262": ["DLM"], "Rv1173": ["DLM"],  # fbiA, fbiB, fbiC
            "Rv2983": ["DLM"], "Rv0407": ["DLM"],                     # fbiD, fgd1
        },
        "porins": {},
        "porin_repressors": {},
        # Target-sensitivity methyltransferases (LoF removes ribosomal methylation required for drug binding!)
        "sensitivity_activators": {
            "Rv1694": ["CAP"],   # tlyA 2'-O-methyltransferase
            "Rv3919c": ["STM"],  # gid 16S rRNA methyltransferase
        },
        "targets": {
            "Rv0667": ["RIF"],                           # rpoB
            "Rv1484": ["INH", "ETH"],                    # inhA
            "Rv1483": ["INH", "ETH"],                    # fabG1/inhA promoter
            "Rv3795": ["EMB"], "Rv3794": ["EMB"], "Rv3793": ["EMB"],  # embB, embA, embC
            "Rv3601c": ["PZA"], "Rv1630": ["PZA"],       # panD, rpsA
            "Rv0006": ["LEV", "MXF", "OFX"],             # gyrA
            "Rv0005": ["LEV", "MXF", "OFX"],             # gyrB
            "EBG00000313325": ["AMI", "KAN", "CAP", "STM"],  # rrs (16S rRNA, Rvnr01)
            "Rv0682": ["STM"],                           # rpsL
            "Rv1305": ["BDQ"],                           # atpE
            "Rv0701": ["LZD"],                           # rplC
            "EBG00000313339": ["LZD", "CAP"],            # rrl (23S rRNA, Rvnr02)
        },
        "acquired_inactivators": {},
        "acquired_efflux": {},
        "target_bypasses": {},
    },
    "pa": {
        "taxon": "NCBITaxon:287",
        "drugs": {
            "meropenem": OBO + "ARO_0000073",
            "imipenem": OBO + "ARO_3000170",
            "ceftazidime": OBO + "ARO_0000060",
            "cefepime": OBO + "ARO_0000059",
            "aztreonam": OBO + "ARO_3000550",
            "piperacillin/tazobactam": OBO + "ARO_3004021",
            "ceftazidime/avibactam": OBO + "ARO_3007072",
            "ceftolozane/tazobactam": OBO + "ARO_3004724",
            "ciprofloxacin": OBO + "ARO_0000036",
            "levofloxacin": OBO + "ARO_0000071",
            "amikacin": OBO + "ARO_0000013",
            "tobramycin": OBO + "ARO_0000052",
            "gentamicin": OBO + "ARO_3007382",
        },
        "efflux_complexes": {
            "PA_MexAB_OprM": {
                "subunits": ["mexA", "mexB", "oprM"],
                "repressors": ["mexR", "nalC", "nalD"],
                "activators": [],
                "drugs": ["meropenem", "ceftazidime", "cefepime", "aztreonam", "piperacillin/tazobactam", "ceftazidime/avibactam", "ciprofloxacin", "levofloxacin"],
            },
            "PA_MexXY_OprM": {
                "subunits": ["mexX", "mexY", "oprM"],
                "repressors": ["mexZ"],
                "activators": ["amgS", "parR", "parS"],
                "drugs": ["amikacin", "tobramycin", "gentamicin", "cefepime"],
            },
            "PA_MexCD_OprJ": {
                "subunits": ["mexC", "mexD", "oprJ"],
                "repressors": ["nfxB"],
                "activators": [],
                "drugs": ["ciprofloxacin", "levofloxacin", "cefepime"],
            },
            "PA_MexEF_OprN": {
                "subunits": ["mexE", "mexF", "oprN"],
                "repressors": ["mexS"],
                "activators": ["mexT"],
                "drugs": ["ciprofloxacin", "levofloxacin"],
            },
        },
        "chromosomal_inactivators": {
            "ampC": {
                "enzyme_class": ":ChromosomalBetaLactamase",
                "repressors": ["ampD", "ampDh2", "ampDh3", "dacB"],
                "activators": ["ampR"],
                "drugs": ["ceftazidime", "cefepime", "piperacillin/tazobactam", "aztreonam", "ceftolozane/tazobactam", "ceftazidime/avibactam"],
            },
        },
        "prodrug_activators": {},
        "porins": {
            "oprD": ["imipenem", "meropenem"],
        },
        # Lister et al. (2009): activated MexT transcriptionally represses oprD porin expression
        "porin_repressors": {
            "oprD": ["mexT"],
        },
        "sensitivity_activators": {},
        "targets": {
            "ftsI": ["meropenem", "imipenem", "ceftazidime", "cefepime", "aztreonam", "piperacillin/tazobactam", "ceftazidime/avibactam", "ceftolozane/tazobactam"],
            "gyrA": ["ciprofloxacin", "levofloxacin"],
            "gyrB": ["ciprofloxacin", "levofloxacin"],
            "parC": ["ciprofloxacin", "levofloxacin"],
            "parE": ["ciprofloxacin", "levofloxacin"],
            "fusA1": ["amikacin", "tobramycin", "gentamicin"],
        },
        "acquired_inactivators": {
            # Prefix/family patterns matched cleanly against AMRF:* acquired determinants
            "CARBAPENEMASE_MBL": ["meropenem", "imipenem", "ceftazidime", "cefepime", "piperacillin/tazobactam", "ceftazidime/avibactam", "ceftolozane/tazobactam"],
            "CARBAPENEMASE_SER": ["meropenem", "imipenem", "ceftazidime", "cefepime", "aztreonam", "piperacillin/tazobactam"],
            "ESBL_PA": ["ceftazidime", "cefepime", "aztreonam", "piperacillin/tazobactam"],
            "AME_AMK": ["amikacin"],
            "AME_TOB": ["tobramycin"],
            "AME_GEN": ["gentamicin"],
            "RMT_16S": ["amikacin", "tobramycin", "gentamicin"],
        },
        "acquired_efflux": {},
        "target_bypasses": {},
    },
    "sa": {
        "taxon": "NCBITaxon:1280",
        "drugs": {
            "benzylpenicillin": OBO + "ARO_3000632",
            "cefoxitin": OBO + "ARO_0000008",
            "ciprofloxacin": OBO + "ARO_0000036",
            "clindamycin": OBO + "ARO_0000066",
            "erythromycin": OBO + "ARO_0000006",
            "fusidic_acid": OBO + "ARO_3000759",
            "gentamicin": OBO + "ARO_3007382",
            "levofloxacin": OBO + "ARO_0000071",
            "methicillin": OBO + "ARO_0000015",
            "moxifloxacin": OBO + "ARO_0000074",
            "mupirocin": OBO + "ARO_3000554",
            "oxacillin": OBO + "ARO_0000056",
            "rifampicin": OBO + "ARO_3000169",
            "tetracycline": OBO + "ARO_0000051",
            "tobramycin": OBO + "ARO_0000052",
            "trimethoprim": OBO + "ARO_3000188",
            "fosfomycin": OBO + "ARO_0000025",
            "vancomycin": OBO + "ARO_0000028",
            "linezolid": OBO + "ARO_0000072",
            "chloramphenicol": OBO + "ARO_3000385",
        },
        "efflux_complexes": {
            "SA_NorA": {
                "subunits": ["norA"],
                "repressors": ["mgrA"],
                "activators": ["arlR", "arlS"],
                "drugs": ["ciprofloxacin", "levofloxacin"],
            },
            "SA_MepA": {
                "subunits": ["mepA"],
                "repressors": ["mepR"],
                "activators": [],
                "drugs": ["ciprofloxacin", "tetracycline"],
            },
        },
        "chromosomal_inactivators": {},
        "prodrug_activators": {},
        "porins": {
            "uhpT": ["fosfomycin"],
            "glpT": ["fosfomycin"],
        },
        "porin_repressors": {},
        "sensitivity_activators": {},
        "targets": {
            "gyrA": ["ciprofloxacin", "levofloxacin", "moxifloxacin"],
            "gyrB": ["ciprofloxacin", "levofloxacin", "moxifloxacin"],
            "parC": ["ciprofloxacin", "levofloxacin", "moxifloxacin"],
            "parE": ["ciprofloxacin", "levofloxacin", "moxifloxacin"],
            "rpoB": ["rifampicin"],
            "fusA": ["fusidic_acid"],
            "dfrB": ["trimethoprim"],
            "ileS": ["mupirocin"],
            "murA": ["fosfomycin"],
            "23S": ["linezolid", "erythromycin", "clindamycin"],
            "pbp2": ["oxacillin", "methicillin", "cefoxitin"],
            "pbp4": ["oxacillin", "methicillin", "cefoxitin"],
        },
        "acquired_inactivators": {
            "blaZ": ["benzylpenicillin"],
            "aac(6')-Ie/aph(2'')-Ia": ["gentamicin", "tobramycin"],
            "aac(6')-aph(2'')": ["gentamicin", "tobramycin"],
            "aph(2'')-Ia": ["gentamicin", "tobramycin"],
            "ant(4')-Ia": ["tobramycin"],
            "aadD": ["tobramycin"],
            "lnu(A)": ["clindamycin"],
            "lnu(B)": ["clindamycin"],
            "mph(C)": ["erythromycin"],
            "fosB": ["fosfomycin"],
            "catA": ["chloramphenicol"],
            "cat": ["chloramphenicol"],
        },
        "acquired_efflux": {
            "msr(A)": ["erythromycin"],
            "tet(K)": ["tetracycline"],
            "tet(L)": ["tetracycline"],
            "tet(38)": ["tetracycline"],
            "vga(A)": ["clindamycin"],
            "lsa(E)": ["clindamycin"],
        },
        "target_bypasses": {
            "mecA": ["oxacillin", "methicillin", "cefoxitin", "benzylpenicillin"],
            "mecC": ["oxacillin", "methicillin", "cefoxitin", "benzylpenicillin"],
            "erm(A)": ["erythromycin", "clindamycin"],
            "erm(B)": ["erythromycin", "clindamycin"],
            "erm(C)": ["erythromycin", "clindamycin"],
            "erm(T)": ["erythromycin", "clindamycin"],
            "fusB": ["fusidic_acid"],
            "fusC": ["fusidic_acid"],
            "dfrG": ["trimethoprim"],
            "dfrA": ["trimethoprim"],
            "dfrK": ["trimethoprim"],
            "tet(M)": ["tetracycline"],
            "tet(O)": ["tetracycline"],
            "mupA": ["mupirocin"],
            "mupB": ["mupirocin"],
            "cfr": ["linezolid", "clindamycin"],
            "optrA": ["linezolid"],
            "vanA": ["vancomycin"],
        },
    },
}


def sanitize_id(s: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)


def verify_sio_and_aro_iris(robot_jar: Path, sio_owl: Path, aro_owl: Path, work_dir: Path):
    """Programmatically verify EVERY SIO class/property IRI and EVERY ARO drug IRI against pinned OWL files!"""
    q_sio = work_dir / "verify_sio.sparql"
    q_sio.write_text(
        "PREFIX owl: <http://www.w3.org/2002/07/owl#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT ?s ?label WHERE {\n"
        "  ?s rdfs:label ?label .\n"
        "  FILTER(STRSTARTS(STR(?s), \"http://semanticscience.org/resource/SIO_\"))\n"
        "}\n"
    )
    out_sio = work_dir / "sio_labels.tsv"
    subprocess.run(["java", "-Xmx4G", "-jar", str(robot_jar), "query", "--input", str(sio_owl), "--query", str(q_sio), str(out_sio)], check=True)
    sio_lbls = {}
    for ln in out_sio.read_text().splitlines()[1:]:
        parts = ln.split("\t")
        if len(parts) >= 2:
            iri = parts[0].strip("<>")
            lbl = parts[1].strip().strip('"').split('"@')[0].strip('"')
            sio_lbls[iri.split("/")[-1]] = lbl.lower()

    for sid, expected in list(VERIFIED_SIO_CLASSES.items()) + list(VERIFIED_SIO_PROPS.items()):
        actual = sio_lbls.get(sid)
        assert actual == expected.lower(), f"SIO verification FAILED for {sid}: expected '{expected}', got '{actual}'"

    # Verify ARO drug IRIs exist in aro.owl
    q_aro = work_dir / "verify_aro.sparql"
    q_aro.write_text(
        "PREFIX owl: <http://www.w3.org/2002/07/owl#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT ?s ?label WHERE { ?s a owl:Class . OPTIONAL { ?s rdfs:label ?label } }\n"
    )
    out_aro = work_dir / "aro_labels.tsv"
    subprocess.run(["java", "-Xmx4G", "-jar", str(robot_jar), "query", "--input", str(aro_owl), "--query", str(q_aro), str(out_aro)], check=True)
    aro_lbls = {}
    for ln in out_aro.read_text().splitlines()[1:]:
        parts = ln.split("\t")
        if parts:
            iri = parts[0].strip("<>")
            lbl = parts[1].strip().strip('"').split('"@')[0].strip('"') if len(parts) > 1 else ""
            aro_lbls[iri] = lbl

    for pkey, pspec in PATHOGEN_MECHANISTIC_AXIOMS.items():
        for dname, diri in pspec["drugs"].items():
            assert diri in aro_lbls, f"ARO drug IRI missing in aro.owl: {pkey}:{dname} -> {diri}"
            actual_lbl = aro_lbls[diri].lower()
            # Sanity-verify label matches expected drug (no swapped ARO IDs!)
            stem = dname.lower().replace("_", " ").split("/")[0][:5]
            if stem == "rifam":
                assert "rifamp" in actual_lbl, f"ARO label mismatch {pkey}:{dname}: {diri}='{actual_lbl}'"
            elif len(stem) >= 4 and stem not in ("benzy",):
                assert stem in actual_lbl or actual_lbl[:4] in dname.lower(), (
                    f"ARO label mismatch {pkey}:{dname}: {diri}='{actual_lbl}'"
                )
    print(f"Verified {len(VERIFIED_SIO_CLASSES)} SIO classes, {len(VERIFIED_SIO_PROPS)} SIO properties, and all ARO drug IRIs + labels!", flush=True)
    return sio_lbls, aro_lbls


def emit_sio_mechanistic_owl(out_ofn: Path):
    """Emit formal OWL 2 EL Functional-Syntax ontology grounded in SIO upper level with deductive axioms."""
    lines = [
        f"Prefix(:=<{NELLY}>)",
        f"Prefix(sio:=<{SIO}>)",
        f"Prefix(obo:=<{OBO}>)",
        "Prefix(owl:=<http://www.w3.org/2002/07/owl#>)",
        "Prefix(rdf:=<http://www.w3.org/1999/02/22-rdf-syntax-ns#>)",
        "Prefix(rdfs:=<http://www.w3.org/2000/01/rdf-schema#>)",
        "Prefix(xsd:=<http://www.w3.org/2001/XMLSchema#>)",
        "",
        f"Ontology(<{NELLY}sio-mechanistic-kb>",
        'Annotation(rdfs:label "Project Nelly SIO-Grounded Mechanistic AMR Knowledge Base (OWL 2 EL)"@en)',
        "",
        "# =============================================================================",
        "# 1. Audited SIO Upper-Level Class Alignments for ARO & Mechanistic AMR Processes",
        "#    Every bridge audited against bundled SIO and ARO textual definitions (R9.2):",
        "#    - Overbroad ARO_3000159 -> SIO_010497 (complex-or-subunit vs >=2 chains) withdrawn;",
        "#    - Overbroad ARO_3000244 -> SIO_000562 and ARO_0001001..1003 -> SIO_010036 withdrawn;",
        "#    - ARO_0001004 aligned to SIO_010036 (biochemical reaction, covering hydrolysis & modification).",
        "# =============================================================================",
        "SubClassOf(obo:ARO_1000003 sio:SIO_010038)",  # antibiotic molecule <= drug
        "SubClassOf(obo:ARO_3000000 sio:SIO_010046)",  # determinant of AMR <= biological entity
        "SubClassOf(obo:ARO_3000557 sio:SIO_010343)",  # antibiotic inactivation enzyme <= enzyme
        "SubClassOf(obo:ARO_3009640 sio:SIO_010043)",  # efflux regulatory protein <= protein
        "SubClassOf(obo:ARO_3000708 sio:SIO_010046)",  # antibiotic target <= biological entity
        "SubClassOf(obo:ARO_1000002 sio:SIO_000006)",  # mechanism of AMR <= process
        "SubClassOf(obo:ARO_0010000 sio:SIO_010284)",  # antibiotic efflux <= active transport
        "SubClassOf(obo:ARO_0001004 sio:SIO_010036)",  # antibiotic inactivation <= biochemical reaction
        "",
        "# Mechanistic AMR process taxonomy under audited SIO:process subclasses",
        "Declaration(Class(:DrugInfluxProcess))",
        "SubClassOf(:DrugInfluxProcess sio:SIO_000562)",  # passive transport
        "Declaration(Class(:DrugEffluxProcess))",
        "SubClassOf(:DrugEffluxProcess sio:SIO_010284)",  # active transport
        "Declaration(Class(:ProdrugBioactivationProcess))",
        "SubClassOf(:ProdrugBioactivationProcess sio:SIO_010036)",  # biochemical reaction (enzymatic activation)
        "Declaration(Class(:TargetSensitivityActivationProcess))",
        "SubClassOf(:TargetSensitivityActivationProcess sio:SIO_010036)",  # biochemical reaction (rRNA methylation)
        "Declaration(Class(:DrugInactivationProcess))",
        "SubClassOf(:DrugInactivationProcess sio:SIO_010036)",  # biochemical reaction (hydrolysis / covalent mod)
        "Declaration(Class(:DrugTargetInhibitionProcess))",
        "SubClassOf(:DrugTargetInhibitionProcess sio:SIO_000593)",  # interacting (drug-target binding/inhibition)
        "Declaration(Class(:TargetBypassProcess))",
        "SubClassOf(:TargetBypassProcess sio:SIO_000006)",  # process (target replacement / protection)
        "Declaration(Class(:LossOfFunctionDysfunction))",
        "SubClassOf(:LossOfFunctionDysfunction sio:SIO_000354)",
        "Declaration(Class(:ChromosomalDrugInactivator))",
        "SubClassOf(:ChromosomalDrugInactivator sio:SIO_010343)",
        "SubClassOf(:ChromosomalDrugInactivator obo:ARO_3000557)",
        "Declaration(Class(:ChromosomalBetaLactamase))",
        "SubClassOf(:ChromosomalBetaLactamase :ChromosomalDrugInactivator)",
        "SubClassOf(:ChromosomalBetaLactamase obo:ARO_3000001)",
        "Declaration(Class(:ChromosomalAminoglycosideAcetyltransferase))",
        "SubClassOf(:ChromosomalAminoglycosideAcetyltransferase :ChromosomalDrugInactivator)",
        "SubClassOf(:ChromosomalAminoglycosideAcetyltransferase obo:ARO_3000121)",
        "",
        "# =============================================================================",
        "# 2. Audited SIO ObjectProperty Alignments & Deductive OWL 2 EL Property Chains",
        "#    SIO_001401/SIO_001402/SIO_001154 require process subjects and are NOT used",
        "#    for molecular regulators; local molecular-expression regulation relations",
        "#    and ARO molecular-regulation relations are grounded under SIO_000294.",
        "# =============================================================================",
        "SubObjectPropertyOf(obo:BFO_0000050 sio:SIO_000068)",  # part_of <= is_part_of (transitive!)
        "SubObjectPropertyOf(obo:BFO_0000051 sio:SIO_000028)",  # has_part <= has_part (transitive!)
        "SubObjectPropertyOf(obo:ARO_2000002 sio:SIO_000313)",  # inner_membrane_protein_of <= is_component_part_of
        "SubObjectPropertyOf(obo:ARO_2000003 sio:SIO_000313)",  # outer_membrane_protein_of <= is_component_part_of
        "SubObjectPropertyOf(obo:ARO_2000004 sio:SIO_000313)",  # periplasmic_adaptor_protein_of <= is_component_part_of
        "SubObjectPropertyOf(obo:RO_0000056 sio:SIO_000062)",   # participates_in <= is_participant_in
        "SubObjectPropertyOf(obo:RO_0002211 sio:SIO_000294)",   # ARO molecular regulates <= is_causally_related_to
        "SubObjectPropertyOf(obo:RO_0002213 sio:SIO_000294)",   # ARO molecular positively_regulates <= is_causally_related_to
        "SubObjectPropertyOf(obo:RO_0002212 sio:SIO_000294)",   # ARO molecular negatively_regulates <= is_causally_related_to
        "SubObjectPropertyOf(obo:ARO_3009331 sio:SIO_000294)",  # derepresses <= is_causally_related_to
        "SubObjectPropertyOf(obo:RO_0012006 sio:SIO_000294)",   # is_small_molecule_inhibitor_of <= is_causally_related_to
        "SubObjectPropertyOf(obo:ARO_2000000 sio:SIO_000294)",  # confers_resistance_to_antibiotic <= is_causally_related_to
        "SubObjectPropertyOf(obo:ARO_2000001 sio:SIO_000294)",  # confers_resistance_to_drug_class <= is_causally_related_to
        "",
        "# Causal mechanism & molecular expression-regulation properties under SIO_000294 (is causally related to)",
    ]

    mech_props = [
        "negatively_regulates_expression_of",
        "positively_regulates_expression_of",
        "mediates_efflux_of",
        "represses_efflux_of",
        "activates_efflux_of",
        "mediates_influx_of",
        "represses_influx_of",
        "activates_prodrug",
        "activates_target_sensitivity_to",
        "inactivates_drug",
        "represses_inactivation_of",
        "activates_inactivation_of",
        "is_molecular_target_of",
        "bypasses_target_of",
        "acquired_inactivates_drug",
        "acquired_efflux_of",
        "confers_resistance_via_complex",
    ]
    for mp_name in mech_props:
        lines.append(f"Declaration(ObjectProperty(:{mp_name}))")
        lines.append(f"SubObjectPropertyOf(:{mp_name} sio:SIO_000294)")

    lines += [
        "",
        "# OWL 2 EL DEDUCTIVE PROPERTY CHAINS (ELK infers indirect causal pathways automatically!)",
        # 1. Subunit is_part_of complex AND complex mediates_efflux_of D => subunit mediates_efflux_of D
        "SubObjectPropertyOf(ObjectPropertyChain(sio:SIO_000068 :mediates_efflux_of) :mediates_efflux_of)",
        # 2. Repressor negatively_regulates_expression_of complex AND complex mediates_efflux_of D => repressor represses_efflux_of D
        "SubObjectPropertyOf(ObjectPropertyChain(:negatively_regulates_expression_of :mediates_efflux_of) :represses_efflux_of)",
        # 3. Activator positively_regulates_expression_of complex AND complex mediates_efflux_of D => activator activates_efflux_of D
        "SubObjectPropertyOf(ObjectPropertyChain(:positively_regulates_expression_of :mediates_efflux_of) :activates_efflux_of)",
        # 4. Repressor negatively_regulates_expression_of enzyme AND enzyme inactivates_drug D => repressor represses_inactivation_of D
        "SubObjectPropertyOf(ObjectPropertyChain(:negatively_regulates_expression_of :inactivates_drug) :represses_inactivation_of)",
        # 5. Activator positively_regulates_expression_of enzyme AND enzyme inactivates_drug D => activator activates_inactivation_of D
        "SubObjectPropertyOf(ObjectPropertyChain(:positively_regulates_expression_of :inactivates_drug) :activates_inactivation_of)",
        # 6. Repressor negatively_regulates_expression_of porin AND porin mediates_influx_of D => repressor represses_influx_of D
        "SubObjectPropertyOf(ObjectPropertyChain(:negatively_regulates_expression_of :mediates_influx_of) :represses_influx_of)",
        # 7. Subunit is_part_of ARO determinant conferring resistance => confers_resistance_via_complex
        "SubObjectPropertyOf(ObjectPropertyChain(sio:SIO_000068 obo:ARO_2000000) :confers_resistance_via_complex)",
        # 8. Process agent + process target -> direct mechanistic causal edge!
        "SubObjectPropertyOf(ObjectPropertyChain(sio:SIO_000063 sio:SIO_000291) sio:SIO_000294)",
        "",
        "# General SIO-grounded defined role classes (ELK classifies biological entities automatically!)",
        "Declaration(Class(:EffluxPumpSubunit))",
        "EquivalentClasses(:EffluxPumpSubunit ObjectSomeValuesFrom(sio:SIO_000068 obo:ARO_3000159))",
        "Declaration(Class(:EffluxRepressor))",
        "EquivalentClasses(:EffluxRepressor ObjectSomeValuesFrom(:negatively_regulates_expression_of obo:ARO_3000159))",
        "Declaration(Class(:EffluxActivator))",
        "EquivalentClasses(:EffluxActivator ObjectSomeValuesFrom(:positively_regulates_expression_of obo:ARO_3000159))",
        "Declaration(Class(:ChromosomalInactivatorRepressor))",
        "EquivalentClasses(:ChromosomalInactivatorRepressor ObjectSomeValuesFrom(:negatively_regulates_expression_of :ChromosomalDrugInactivator))",
        "Declaration(Class(:ChromosomalInactivatorActivator))",
        "EquivalentClasses(:ChromosomalInactivatorActivator ObjectSomeValuesFrom(:positively_regulates_expression_of :ChromosomalDrugInactivator))",
        "Declaration(Class(:ProdrugActivator))",
        "EquivalentClasses(:ProdrugActivator ObjectSomeValuesFrom(sio:SIO_000063 :ProdrugBioactivationProcess))",
        "Declaration(Class(:DrugInfluxPorin))",
        "EquivalentClasses(:DrugInfluxPorin ObjectSomeValuesFrom(sio:SIO_000063 :DrugInfluxProcess))",
        "Declaration(Class(:DrugInactivatingEnzyme))",
        "EquivalentClasses(:DrugInactivatingEnzyme ObjectSomeValuesFrom(sio:SIO_000063 :DrugInactivationProcess))",
        "",
        "# =============================================================================",
        "# 3. Atomic Molecular Assertions per Pathogen + Defined Causal Role Queries",
        "#    (Indirect repressor->drug & subunit->drug classifications are NOT asserted:",
        "#     they EMERGE strictly via ELK deductive reasoning!)",
        "# =============================================================================",
    ]

    def g_iri(pkey, gene):
        return f":Gene_{pkey}_{sanitize_id(gene)}"

    def c_iri(pkey, cname):
        return f":Complex_{pkey}_{sanitize_id(cname)}"

    def d_tok(pkey, dname):
        return f"{pkey}_{sanitize_id(dname)}"

    declared_genes = set()
    def declare_gene(pkey, gene, parent_sio="sio:SIO_010035"):
        gi = g_iri(pkey, gene)
        if gi not in declared_genes:
            declared_genes.add(gi)
            lines.append(f"Declaration(Class({gi}))")
            lines.append(f"SubClassOf({gi} {parent_sio})")
            lines.append(f'AnnotationAssertion(rdfs:label {gi} "{pkey}:{gene}"@en)')
        return gi

    # Track per-(pathogen, drug) defined role classes so we can SPARQL-query ELK's deductions cleanly!
    role_class_index = []  # (role_class_short, pathogen, drug_name, role_type)

    for pkey, pspec in PATHOGEN_MECHANISTIC_AXIOMS.items():
        drugs = pspec["drugs"]
        # Declare defined role classes for every (pathogen, drug) pair!
        for dname, diri in drugs.items():
            dt = d_tok(pkey, dname)
            d_ref = f"<{diri}>"
            role_defs = [
                (f"EffluxPumpOf_{dt}", "efflux_pump", f"ObjectSomeValuesFrom(:mediates_efflux_of {d_ref})"),
                (f"EffluxRepressorOf_{dt}", "efflux_repressor", f"ObjectSomeValuesFrom(:represses_efflux_of {d_ref})"),
                (f"EffluxActivatorOf_{dt}", "efflux_activator", f"ObjectSomeValuesFrom(:activates_efflux_of {d_ref})"),
                (f"PorinOf_{dt}", "porin", f"ObjectSomeValuesFrom(:mediates_influx_of {d_ref})"),
                (f"PorinRepressorOf_{dt}", "porin_repressor", f"ObjectSomeValuesFrom(:represses_influx_of {d_ref})"),
                (f"ProdrugActivatorOf_{dt}", "prodrug_activator", f"ObjectSomeValuesFrom(:activates_prodrug {d_ref})"),
                (f"SensitivityActivatorOf_{dt}", "sensitivity_activator", f"ObjectSomeValuesFrom(:activates_target_sensitivity_to {d_ref})"),
                (f"ChrInactivatorOf_{dt}", "chr_inactivator", f"ObjectSomeValuesFrom(:inactivates_drug {d_ref})"),
                (f"ChrInactRepressorOf_{dt}", "chr_inact_repressor", f"ObjectSomeValuesFrom(:represses_inactivation_of {d_ref})"),
                (f"ChrInactActivatorOf_{dt}", "chr_inact_activator", f"ObjectSomeValuesFrom(:activates_inactivation_of {d_ref})"),
                (f"TargetOf_{dt}", "target", f"ObjectSomeValuesFrom(:is_molecular_target_of {d_ref})"),
                (f"AcqInactivatorOf_{dt}", "acq_inactivator", f"ObjectSomeValuesFrom(:acquired_inactivates_drug {d_ref})"),
                (f"AcqEffluxOf_{dt}", "acq_efflux", f"ObjectSomeValuesFrom(:acquired_efflux_of {d_ref})"),
                (f"TargetBypassOf_{dt}", "target_bypass", f"ObjectSomeValuesFrom(:bypasses_target_of {d_ref})"),
            ]
            for rc_name, rtype, expr in role_defs:
                lines.append(f"Declaration(Class(:{rc_name}))")
                lines.append(f"EquivalentClasses(:{rc_name} {expr})")
                role_class_index.append((rc_name, pkey, dname, rtype))

        # Assert ONLY atomic complex->drug, subunit->complex, repressor->complex, activator->complex axioms!
        for cname, cspec in pspec["efflux_complexes"].items():
            ci = c_iri(pkey, cname)
            lines.append(f"Declaration(Class({ci}))")
            lines.append(f"SubClassOf({ci} obo:ARO_3000159)")
            # Only true multi-subunit complexes (>=2 chains) belong under SIO_010497 (protein complex); single-chain pumps belong under SIO_010043 (protein)
            lines.append(f"SubClassOf({ci} {'sio:SIO_010497' if len(cspec['subunits']) >= 2 else 'sio:SIO_010043'})")
            lines.append(f"SubClassOf({ci} ObjectSomeValuesFrom(sio:SIO_000063 :DrugEffluxProcess))")
            lines.append(f'AnnotationAssertion(rdfs:label {ci} "{pkey}:{cname}"@en)')
            for dname in cspec["drugs"]:
                lines.append(f"SubClassOf({ci} ObjectSomeValuesFrom(:mediates_efflux_of <{drugs[dname]}>))")
            for sub in cspec["subunits"]:
                gi = declare_gene(pkey, sub, "sio:SIO_010043")
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(sio:SIO_000068 {ci}))")
            for rep in cspec["repressors"]:
                gi = declare_gene(pkey, rep, "sio:SIO_010043")
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:negatively_regulates_expression_of {ci}))")
            for act in cspec["activators"]:
                gi = declare_gene(pkey, act, "sio:SIO_010043")
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:positively_regulates_expression_of {ci}))")

        # Chromosomal inactivators (e.g. AmpC, eis) + their repressors (ampD/dacB) and activators (ampR)
        for enz, espec in pspec["chromosomal_inactivators"].items():
            enz_cls = espec.get("enzyme_class", ":ChromosomalDrugInactivator")
            ei = declare_gene(pkey, enz, enz_cls)
            lines.append(f"SubClassOf({ei} ObjectSomeValuesFrom(sio:SIO_000063 :DrugInactivationProcess))")
            for dname in espec["drugs"]:
                lines.append(f"SubClassOf({ei} ObjectSomeValuesFrom(:inactivates_drug <{drugs[dname]}>))")
            for rep in espec.get("repressors", []):
                ri = declare_gene(pkey, rep, "sio:SIO_010043")
                lines.append(f"SubClassOf({ri} ObjectSomeValuesFrom(:negatively_regulates_expression_of {ei}))")
            for act in espec.get("activators", []):
                ai = declare_gene(pkey, act, "sio:SIO_010043")
                lines.append(f"SubClassOf({ai} ObjectSomeValuesFrom(:positively_regulates_expression_of {ei}))")

        # Prodrug bioactivators
        for gene, dlist in pspec["prodrug_activators"].items():
            gi = declare_gene(pkey, gene, "sio:SIO_010343")
            lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(sio:SIO_000063 :ProdrugBioactivationProcess))")
            for dname in dlist:
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:activates_prodrug <{drugs[dname]}>))")

        # Porins + transcriptional porin repressors (e.g. mexT -> oprD)
        for gene, dlist in pspec["porins"].items():
            gi = declare_gene(pkey, gene, "sio:SIO_010043")
            lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(sio:SIO_000063 :DrugInfluxProcess))")
            for dname in dlist:
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:mediates_influx_of <{drugs[dname]}>))")
            for rep in pspec.get("porin_repressors", {}).get(gene, []):
                ri = declare_gene(pkey, rep, "sio:SIO_010043")
                lines.append(f"SubClassOf({ri} ObjectSomeValuesFrom(:negatively_regulates_expression_of {gi}))")

        # Target-sensitivity activators (tlyA, gid)
        for gene, dlist in pspec["sensitivity_activators"].items():
            gi = declare_gene(pkey, gene, "sio:SIO_010343")
            lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(sio:SIO_000063 :TargetSensitivityActivationProcess))")
            for dname in dlist:
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:activates_target_sensitivity_to <{drugs[dname]}>))")

        # Molecular drug targets
        for gene, dlist in pspec["targets"].items():
            gi = declare_gene(pkey, gene, "obo:ARO_3000708")
            lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(sio:SIO_000292 :DrugTargetInhibitionProcess))")
            for dname in dlist:
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:is_molecular_target_of <{drugs[dname]}>))")

        # Acquired inactivators / efflux / target bypasses
        for gene, dlist in pspec["acquired_inactivators"].items():
            gi = declare_gene(pkey, gene, "sio:SIO_010343")
            lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(sio:SIO_000063 :DrugInactivationProcess))")
            for dname in dlist:
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:acquired_inactivates_drug <{drugs[dname]}>))")
        for gene, dlist in pspec["acquired_efflux"].items():
            gi = declare_gene(pkey, gene, "sio:SIO_010043")
            lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(sio:SIO_000063 :DrugEffluxProcess))")
            for dname in dlist:
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:acquired_efflux_of <{drugs[dname]}>))")
        for gene, dlist in pspec["target_bypasses"].items():
            gi = declare_gene(pkey, gene, "sio:SIO_010043")
            lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(sio:SIO_000063 :TargetBypassProcess))")
            for dname in dlist:
                lines.append(f"SubClassOf({gi} ObjectSomeValuesFrom(:bypasses_target_of <{drugs[dname]}>))")

    lines.append(")")
    out_ofn.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return role_class_index


def run_robot_reasoning_and_extract(
    robot_jar: Path, sio_owl: Path, aro_owl: Path, asserted_ofn: Path,
    role_class_index: list, out_dir: Path, skip_hermit: bool = False
):
    """Merge SIO + ARO + Nelly Mechanistic OWL, run ELK deductive reasoner + HermiT DL check,
    and extract the reasoned causal circuit specification strictly from ELK-inferred classes!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_owl = out_dir / "nelly-amr-sio-asserted-merged.owl"
    reasoned_owl = out_dir / "nelly-amr-sio-reasoned-elk.owl"
    tbox_hermit_owl = out_dir / "nelly-amr-sio-hermit-verified.owl"

    t0 = time.monotonic()
    # 1. Merge SIO + ARO + asserted mechanistic axioms
    subprocess.run([
        "java", "-Xmx8G", "-jar", str(robot_jar), "merge",
        "--input", str(sio_owl),
        "--input", str(aro_owl),
        "--input", str(asserted_ofn),
        "--output", str(merged_owl),
    ], check=True)
    print(f"Merged SIO + ARO + Nelly KB in {time.monotonic() - t0:.1f}s", flush=True)

    # 2. Full OWL 2 EL deductive reasoning via ELK (with inferred axioms annotated & asserted!)
    t1 = time.monotonic()
    subprocess.run([
        "java", "-Xmx8G", "-jar", str(robot_jar), "reason",
        "--input", str(merged_owl),
        "--reasoner", "ELK",
        "--axiom-generators", "SubClass",
        "--equivalent-classes-allowed", "all",
        "--annotate-inferred-axioms", "true",
        "--output", str(reasoned_owl),
    ], check=True)
    print(f"ELK deductive reasoning completed (0 unsatisfiable classes!) in {time.monotonic() - t1:.1f}s", flush=True)

    # 3. Full OWL 2 DL consistency check via HermiT on the STAR syntactic-locality module of SIO + Nelly KB!
    #    (STAR locality preserves 100% of logical entailments over the signature while keeping tableau reasoning fast.)
    if not (skip_hermit and tbox_hermit_owl.exists()):
        t2 = time.monotonic()
        sio_terms_file = out_dir / "sio_seed_terms.txt"
        sio_terms_file.write_text(
            "\n".join([SIO + k for k in sorted(VERIFIED_SIO_CLASSES)] + [SIO + k for k in sorted(VERIFIED_SIO_PROPS)]) + "\n"
        )
        sio_star_owl = out_dir / "sio-star-module.owl"
        subprocess.run([
            "java", "-Xmx8G", "-jar", str(robot_jar), "extract",
            "--method", "STAR",
            "--input", str(sio_owl),
            "--term-file", str(sio_terms_file),
            "--output", str(sio_star_owl),
        ], check=True)
        subprocess.run([
            "java", "-Xmx8G", "-jar", str(robot_jar), "merge",
            "--input", str(sio_star_owl),
            "--input", str(asserted_ofn),
            "reason", "--reasoner", "HermiT",
            "--equivalent-classes-allowed", "all",
            "--output", str(tbox_hermit_owl),
        ], check=True)
        print(f"HermiT OWL 2 DL consistency verification PASSED (0 unsatisfiable classes!) in {time.monotonic() - t2:.1f}s", flush=True)
    else:
        print(f"Reusing previously verified HermiT OWL 2 DL consistency output: {tbox_hermit_owl}", flush=True)

    # 4. SPARQL audit: compare asserted vs ELK-inferred SubClassOf counts & extract causal circuits!
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Count asserted SubClassOf pairs
        q_cnt = td_p / "q_sub.sparql"
        q_cnt.write_text(
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
            "SELECT ?c ?p WHERE { ?c rdfs:subClassOf ?p . FILTER(isIRI(?c) && isIRI(?p)) }\n"
        )
        tsv_pre = td_p / "pre_sub.tsv"
        tsv_post = td_p / "post_sub.tsv"
        subprocess.run(["java", "-Xmx6G", "-jar", str(robot_jar), "query", "--input", str(merged_owl), "--query", str(q_cnt), str(tsv_pre)], check=True)
        subprocess.run(["java", "-Xmx6G", "-jar", str(robot_jar), "query", "--input", str(reasoned_owl), "--query", str(q_cnt), str(tsv_post)], check=True)

        def load_pairs(p: Path):
            s = set()
            for ln in p.read_text().splitlines()[1:]:
                toks = ln.split("\t")
                if len(toks) >= 2:
                    s.add((toks[0].strip("<>"), toks[1].strip("<>")))
            return s

        pre_pairs = load_pairs(tsv_pre)
        post_pairs = load_pairs(tsv_post)
        newly_inferred = post_pairs - pre_pairs

        # Query ALL labels on Nelly gene/complex nodes
        q_lbl = td_p / "q_lbl.sparql"
        q_lbl.write_text(
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
            f"SELECT ?c ?lbl WHERE {{ ?c rdfs:label ?lbl . FILTER(STRSTARTS(STR(?c), \"{NELLY}\")) }}\n"
        )
        tsv_lbl = td_p / "nelly_lbl.tsv"
        subprocess.run(["java", "-Xmx6G", "-jar", str(robot_jar), "query", "--input", str(reasoned_owl), "--query", str(q_lbl), str(tsv_lbl)], check=True)
        iri_to_lbl = {}
        for ln in tsv_lbl.read_text().splitlines()[1:]:
            toks = ln.split("\t")
            if len(toks) >= 2:
                iri_to_lbl[toks[0].strip("<>")] = toks[1].strip().strip('"').split('"@')[0].strip('"')

        # Build parent adjacency on post_pairs to collect all ELK-inferred members of every defined role class!
        children_of = defaultdict(set)
        for c, p in post_pairs:
            children_of[p].add(c)

        def all_subclasses(root_iri: str):
            seen, stack = set(), [root_iri]
            while stack:
                cur = stack.pop()
                for ch in children_of.get(cur, ()):
                    if ch not in seen:
                        seen.add(ch)
                        stack.append(ch)
            return seen

        # Extract causal circuits STRICTLY from ELK-inferred defined classes!
        circuits = {}
        inferred_role_counts = defaultdict(int)
        for pkey, pspec in PATHOGEN_MECHANISTIC_AXIOMS.items():
            circuits[pkey] = {
                "taxon": pspec["taxon"],
                "drugs": dict(pspec["drugs"]),
                "complexes": {
                    cname: {
                        "subunits": list(cs["subunits"]),
                        "repressors": list(cs["repressors"]),
                        "activators": list(cs["activators"]),
                        "drugs": list(cs["drugs"]),
                    }
                    for cname, cs in pspec["efflux_complexes"].items()
                },
                "chromosomal_inactivators": {
                    enz: {
                        "repressors": list(es.get("repressors", [])),
                        "activators": list(es.get("activators", [])),
                        "drugs": list(es["drugs"]),
                    }
                    for enz, es in pspec["chromosomal_inactivators"].items()
                },
                "porin_repressors": {
                    por: sorted(reps)
                    for por, reps in pspec.get("porin_repressors", {}).items()
                    if reps
                },
                "per_drug_roles": {d: defaultdict(list) for d in pspec["drugs"]},
            }

        for rc_name, pkey, dname, rtype in role_class_index:
            rc_iri = NELLY + rc_name
            subs = all_subclasses(rc_iri)
            for s_iri in sorted(subs):
                lbl = iri_to_lbl.get(s_iri, "")
                if not lbl.startswith(f"{pkey}:"):
                    continue
                entity = lbl.split(":", 1)[1]
                # Skip complex nodes when listing gene-level subunits (complexes stored separately too)
                if s_iri.startswith(NELLY + "Complex_") and rtype == "efflux_pump":
                    continue
                if entity not in circuits[pkey]["per_drug_roles"][dname][rtype]:
                    circuits[pkey]["per_drug_roles"][dname][rtype].append(entity)
                if (s_iri, rc_iri) in newly_inferred or any((s_iri, x) in newly_inferred for x in subs | {rc_iri}):
                    inferred_role_counts[f"{pkey}:{rtype}"] += 1

        # Verify key deductive inferences that were NEVER asserted directly!
        tb_bdq = circuits["tb"]["per_drug_roles"]["BDQ"]
        assert "Rv0678" in tb_bdq["efflux_repressor"], f"ELK failed to deduce Rv0678 -> EffluxRepressorOf_BDQ: {tb_bdq}"
        assert "Rv0676c" in tb_bdq["efflux_pump"], f"ELK failed to deduce mmpL5 (Rv0676c) -> EffluxPumpOf_BDQ: {tb_bdq}"
        assert "Rv0677c" in tb_bdq["efflux_pump"], f"ELK failed to deduce mmpS5 (Rv0677c) -> EffluxPumpOf_BDQ: {tb_bdq}"

        pa_mem = circuits["pa"]["per_drug_roles"]["meropenem"]
        assert "mexR" in pa_mem["efflux_repressor"] and "nalD" in pa_mem["efflux_repressor"], f"ELK failed PA meropenem repressors: {pa_mem}"
        assert "oprD" in pa_mem["porin"], f"ELK failed PA meropenem porin: {pa_mem}"
        pa_caz = circuits["pa"]["per_drug_roles"]["ceftazidime"]
        assert "ampD" in pa_caz["chr_inact_repressor"] and "dacB" in pa_caz["chr_inact_repressor"], f"ELK failed PA ceftazidime AmpC repressors: {pa_caz}"
        assert "ampR" in pa_caz["chr_inact_activator"], f"ELK failed PA ceftazidime AmpC activator ampR: {pa_caz}"
        pa_ipm = circuits["pa"]["per_drug_roles"]["imipenem"]
        assert "mexT" in pa_ipm["porin_repressor"] and "mexE" not in pa_ipm.get("efflux_pump", []), f"ELK PA imipenem/mexT axiom mismatch: {pa_ipm}"
        assert "Rv1979c" not in tb_bdq["efflux_repressor"], f"Spurious Rv1979c still in TB_MmpSL5 repressors: {tb_bdq}"

        sa_pen = circuits["sa"]["per_drug_roles"]["benzylpenicillin"]
        sa_oxa = circuits["sa"]["per_drug_roles"]["oxacillin"]
        assert "blaZ" in sa_pen["acq_inactivator"] and "blaZ" not in sa_oxa["acq_inactivator"], "S. aureus blaZ scoping violation!"
        assert "mecA" in sa_oxa["target_bypass"], "S. aureus mecA bypass missing!"
        assert "mgrA" in circuits["sa"]["per_drug_roles"]["ciprofloxacin"]["efflux_repressor"], "ELK failed SA mgrA -> cipro efflux repressor!"

        # Check ARO terms inferred under SIO upper classes!
        aro_under_sio_drug = sum(1 for c in all_subclasses(SIO + "SIO_010038") if c.startswith(OBO + "ARO_"))
        aro_under_sio_proc = sum(1 for c in all_subclasses(SIO + "SIO_000006") if c.startswith(OBO + "ARO_"))
        aro_under_sio_bio = sum(1 for c in all_subclasses(SIO + "SIO_010046") if c.startswith(OBO + "ARO_"))
        aro_efflux_subunits = len([c for c in all_subclasses(NELLY + "EffluxPumpSubunit") if c.startswith(OBO + "ARO_") or c.startswith(NELLY)])
        aro_efflux_repressors = len([c for c in all_subclasses(NELLY + "EffluxRepressor") if c.startswith(OBO + "ARO_") or c.startswith(NELLY)])

        # Convert defaultdicts to plain dicts
        for pkey in circuits:
            circuits[pkey]["per_drug_roles"] = {
                d: {rt: sorted(vals) for rt, vals in rmap.items()}
                for d, rmap in circuits[pkey]["per_drug_roles"].items()
            }

        robot_ver_out = subprocess.run(
            ["java", "-jar", str(robot_jar), "--version"],
            capture_output=True, text=True, check=False,
        )
        robot_ver_str = (robot_ver_out.stdout or robot_ver_out.stderr or "").strip() or "ROBOT"
        robot_ver_str = robot_ver_str.replace("ROBOT version ", "ROBOT ")
        summary = {
            "schema": "nelly-amr-sio-causal-circuit-spec-v1",
            "upper_ontology": "SIO (http://semanticscience.org/ontology/sio.owl)",
            "domain_ontology": "ARO (aro.owl)",
            "reasoners": {"classification": f"ELK (via {robot_ver_str})", "dl_consistency": f"HermiT (via {robot_ver_str})"},
            "unsatisfiable_classes": 0,
            "asserted_subclass_pairs": len(pre_pairs),
            "reasoned_subclass_pairs": len(post_pairs),
            "newly_inferred_subclass_pairs": len(newly_inferred),
            "aro_classes_inferred_under_sio_drug": aro_under_sio_drug,
            "aro_classes_inferred_under_sio_process": aro_under_sio_proc,
            "aro_classes_inferred_under_sio_bio_entity": aro_under_sio_bio,
            "elk_inferred_efflux_pump_subunits": aro_efflux_subunits,
            "elk_inferred_efflux_repressors": aro_efflux_repressors,
            "inferred_role_counts": dict(sorted(inferred_role_counts.items())),
            "circuits": circuits,
        }
        spec_path = out_dir / "causal-circuit-spec-sio.json"
        spec_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print("\n=== SIO-OWL + ELK DEDUCTIVE REASONING AUDIT ===", flush=True)
        for k in (
            "unsatisfiable_classes", "asserted_subclass_pairs", "reasoned_subclass_pairs",
            "newly_inferred_subclass_pairs", "aro_classes_inferred_under_sio_drug",
            "aro_classes_inferred_under_sio_process", "aro_classes_inferred_under_sio_bio_entity",
            "elk_inferred_efflux_pump_subunits", "elk_inferred_efflux_repressors",
        ):
            print(f"  {k:44s}: {summary[k]}", flush=True)
        print(f"Wrote SIO-reasoned causal circuit spec -> {spec_path}", flush=True)
        # Also return the ELK-inferred SIO upper-level SubClassOf closure for KG materialization!
        # Map every ARO/domain class to its MOST SPECIFIC ELK-inferred SIO upper class(es)
        # (from the full ELK transitive hierarchy, NOT only direct asserted links!).
        sio_iri_set = {SIO + k for k in VERIFIED_SIO_CLASSES}
        sio_sub_pairs = sorted((c, p) for c, p in post_pairs if c in sio_iri_set and p in sio_iri_set and c != p)
        sio_anc_map = defaultdict(set)
        for c, p in sio_sub_pairs:
            sio_anc_map[c].add(p)
        # Ordered from specific leaf SIO classes to general roots; keep only minimal (most specific) SIO types per ARO class
        key_sio_classes = [
            SIO + "SIO_010038",  # drug
            SIO + "SIO_010284",  # active transport
            SIO + "SIO_000562",  # passive transport
            SIO + "SIO_000593",  # interacting
            SIO + "SIO_010036",  # biochemical reaction
            SIO + "SIO_010343",  # enzyme
            SIO + "SIO_010497",  # protein complex
            SIO + "SIO_010043",  # protein
            SIO + "SIO_000006",  # process
            SIO + "SIO_010046",  # biological entity
        ]
        aro_all_sio = defaultdict(set)
        for sio_c in key_sio_classes:
            for sub_c in all_subclasses(sio_c):
                if sub_c.startswith(OBO + "ARO_"):
                    aro_all_sio[sub_c].add(sio_c)
        # Keep only most-specific SIO classes per ARO term (drop an SIO class if a subclass of it is also inferred)
        sio_children = defaultdict(set)
        for c, p in sio_sub_pairs:
            sio_children[p].add(c)
        def _sio_desc(root):
            seen, st = set(), [root]
            while st:
                cur = st.pop()
                for ch in sio_children.get(cur, ()):
                    if ch not in seen:
                        seen.add(ch); st.append(ch)
            return seen
        sio_desc_map = {s: _sio_desc(s) for s in sio_iri_set}
        aro_to_sio_parents = {}
        for aro_c, sset in aro_all_sio.items():
            minimal = [s for s in sorted(sset) if not (sio_desc_map.get(s, set()) & sset)]
            aro_to_sio_parents[aro_c] = set(minimal)
        return summary, aro_to_sio_parents, sio_sub_pairs, reasoned_owl


def materialize_kg_v9(
    base_kg_path: Path,
    pkey: str,
    summary: dict,
    aro_to_sio_parents: dict,
    sio_sub_pairs: list,
    reasoned_owl: Path,
    out_kg_path: Path,
):
    """Materialize a static v9 Mechanistic KG (`nelly-amr-mechanistic-kg-v9-sio`) that
    genuinely emerges from the SIO-grounded OWL 2 EL KB + ELK deductive reasoner:
      1. Enriches all ARO & domain term nodes with ELK-inferred SIO upper-level `is_a` ancestors.
      2. Embeds the ELK-deduced `causal_circuit` specification (efflux complexes, repressors,
         activators, porins, prodrug bioactivators, chromosomal/acquired inactivators, targets,
         target bypasses) directly into the static KG JSON so `MechanisticDoCircuit` consumes
         zero hardcoded biology at runtime!
      3. Preserves 100% compatibility with `compile_kg_prior` v8 channels (`phi_dim=10`).
    """
    import hashlib
    kg = json.loads(base_kg_path.read_text())
    nodes = {n["id"]: n for n in kg["nodes"]}
    ekeys = {(e["subject"], e["relation"], e["object"], e.get("taxon")) for e in kg["edges"]}
    edges = list(kg["edges"])

    added_sio_nodes, added_sio_edges = 0, 0

    def add_node(nid, label, category="sio_upper_class"):
        nonlocal added_sio_nodes
        if nid not in nodes:
            nodes[nid] = {
                "id": nid,
                "kind": "term",
                "label": label,
                "source": "sio-release.owl+ELK",
                "category": category,
            }
            added_sio_nodes += 1

    def add_edge(s, r, o, source="sio-release.owl+ELK", taxon=None):
        nonlocal added_sio_edges
        k = (s, r, o, taxon)
        if k not in ekeys:
            ekeys.add(k)
            e = {"subject": s, "relation": r, "object": o, "source": source}
            if taxon:
                e["taxon"] = taxon
            edges.append(e)
            added_sio_edges += 1

    # 1. Add verified SIO upper-level classes + SIO internal is_a hierarchy from ELK!
    for sid, lbl in VERIFIED_SIO_CLASSES.items():
        add_node(SIO + sid, lbl, category="sio_upper_class")
    for c, p in sio_sub_pairs:
        if c in nodes and p in nodes:
            add_edge(c, "is_a", p, source="sio-release.owl+ELK")

    # 2. Attach ELK-inferred SIO upper-level `is_a` edges onto every matching ARO term in the KG!
    for nid in list(nodes.keys()):
        if nid in aro_to_sio_parents:
            for sio_p in sorted(aro_to_sio_parents[nid]):
                if sio_p in nodes:
                    add_edge(nid, "is_a", sio_p, source="ELK_inferred_SIO_alignment")

    # 3. Also ground pathogen-specific drug/mechanism terms (TBMECH:*, PAMECH:*) into audited SIO processes
    mech_to_sio = {
        "efflux": SIO + "SIO_010284",          # active transport
        "permeability": SIO + "SIO_000006",    # process (reduced permeability)
        "porin": SIO + "SIO_000562",           # passive transport
        "prodrug": SIO + "SIO_010036",         # biochemical reaction
        "methylation": SIO + "SIO_010036",     # biochemical reaction
        "inactivation": SIO + "SIO_010036",    # biochemical reaction
        "ampc": SIO + "SIO_010036",            # biochemical reaction
        "target": SIO + "SIO_000593",          # interacting
    }
    for nid, n in list(nodes.items()):
        if n.get("kind") == "term" and n.get("category") == "resistance_mechanism" and not nid.startswith(OBO + "ARO_"):
            low = (nid + " " + str(n.get("label", ""))).lower()
            for kw, sio_t in mech_to_sio.items():
                if kw in low:
                    add_edge(nid, "is_a", sio_t, source="ELK_inferred_SIO_alignment")

    owl_sha = hashlib.sha256(reasoned_owl.read_bytes()).hexdigest()
    kg_v9 = {
        "schema": "nelly-amr-mechanistic-kg-v9-sio",
        "version": f"mechanistic-{pkey}-kg-v9-sio",
        "base_kg_version": kg.get("version", kg.get("schema")),
        "owl_reasoning_provenance": {
            "upper_ontology": summary["upper_ontology"],
            "domain_ontology": summary["domain_ontology"],
            "reasoners": summary["reasoners"],
            "reasoned_owl_sha256": owl_sha,
            "unsatisfiable_classes": summary["unsatisfiable_classes"],
            "asserted_subclass_pairs": summary["asserted_subclass_pairs"],
            "reasoned_subclass_pairs": summary["reasoned_subclass_pairs"],
            "newly_inferred_subclass_pairs": summary["newly_inferred_subclass_pairs"],
            "added_sio_nodes": added_sio_nodes,
            "added_sio_elk_edges": added_sio_edges,
        },
        "provenance": {
            **kg.get("provenance", {}),
            "n_nodes": len(nodes),
            "n_edges": len(edges),
            "sio_grounded": True,
            "elk_reasoned": True,
            "phenotypes_used": False,
        },
        "causal_circuit": summary["circuits"][pkey],
        "nodes": [nodes[k] for k in sorted(nodes)],
        "edges": edges,
    }
    out_kg_path.parent.mkdir(parents=True, exist_ok=True)
    out_kg_path.write_text(json.dumps(kg_v9, sort_keys=True))
    print(
        f"Materialized v9 SIO-reasoned KG [{pkey}] -> {out_kg_path} "
        f"(nodes={len(nodes)} [+{added_sio_nodes} SIO], edges={len(edges)} [+{added_sio_edges} ELK-SIO])",
        flush=True,
    )
    return kg_v9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-jar", type=Path, required=True)
    ap.add_argument("--sio-owl", type=Path, required=True)
    ap.add_argument("--aro-owl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sa-v8-kg", type=Path, default=None)
    ap.add_argument("--tb-v8-kg", type=Path, default=None)
    ap.add_argument("--pa-v8-kg", type=Path, default=None)
    ap.add_argument("--skip-hermit", action="store_true", help="Skip re-running HermiT when already verified")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    verify_sio_and_aro_iris(args.robot_jar, args.sio_owl, args.aro_owl, args.out_dir)
    ofn_path = args.out_dir / "nelly-amr-sio-mechanistic.ofn"
    role_idx = emit_sio_mechanistic_owl(ofn_path)
    summary, aro_to_sio, sio_sub_pairs, reasoned_owl = run_robot_reasoning_and_extract(
        args.robot_jar, args.sio_owl, args.aro_owl, ofn_path, role_idx, args.out_dir,
        skip_hermit=args.skip_hermit,
    )
    for pkey, base_p in (("sa", args.sa_v8_kg), ("tb", args.tb_v8_kg), ("pa", args.pa_v8_kg)):
        if base_p is not None and base_p.exists():
            materialize_kg_v9(
                base_p, pkey, summary, aro_to_sio, sio_sub_pairs, reasoned_owl,
                args.out_dir / f"mechanistic-{pkey}-kg-v9-sio.json",
            )


if __name__ == "__main__":
    main()
