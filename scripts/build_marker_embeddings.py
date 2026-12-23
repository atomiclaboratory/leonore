#!/usr/bin/env python3

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.marker_ontology import (
    CANONICAL_ANTIGENS_V12,
    MARKER_BIO_PRIORS_V12,
    N_CANONICAL_V12,
    N_HASH_BUCKETS_V12,
    PAD_TOKEN_ID_V12,
    V12_VOCAB_SIZE,
)

OUT_PATH = PROJECT_ROOT / "artifacts" / "v12_r2" / "manifests" / "marker_semantic_embeddings_r2.pt"

ANTIGEN_BIO_DESCRIPTIONS: Dict[str, str] = {
    "cd45": "CD45 PTPRC pan-leukocyte common antigen expressed on all human white blood cells lymphocytes monocytes granulocytes absent on red blood cells platelets debris",
    "viab": "Viability live dead amine reactive dye excluding dead necrotic apoptotic cells high signal indicates dead cell",
    "cd3": "CD3 CD3e T cell receptor complex pan-T cell lineage marker expressed on CD4 helper CD8 cytotoxic gamma-delta NKT cells absent on B cells NK cells monocytes granulocytes",
    "cd4": "CD4 helper T cell co-receptor expressed brightly on CD4 T lymphocytes Treg Th1 Th2 Th17 Tfh dimly on monocytes dendritic cells absent on CD8 T B NK",
    "cd8": "CD8 CD8a CD8b cytotoxic T cell co-receptor expressed brightly on CD8 cytotoxic T cells and CD8alpha homodimer subset of CD3-negative CD56-positive NK cells",
    "cd14": "CD14 LPS co-receptor canonical classical and intermediate monocyte myeloid lineage marker high on monocytes low on non-classical monocytes absent on lymphocytes",
    "cd19": "CD19 canonical pan-B lymphocyte lineage marker expressed on naive memory transitional B cells and plasmablasts absent on T NK myeloid cells",
    "cd56": "CD56 NCAM1 canonical natural killer NK cell lineage marker bright on cytokine CD56bright NK dim on cytotoxic CD56dim NK also on CD3+ NKT cells",
    "hladr": "HLA-DR MHC class II antigen presentation receptor high on B cells monocytes dendritic cells mDC pDC activated T cells absent on basophils neutrophils resting T NK",
    "cd20": "CD20 MS4A1 mature B lymphocyte marker expressed on naive and memory B cells downregulated on plasmablasts and plasma cells",
    "cd16": "CD16 FCGR3A FCGR3B Fc gamma receptor III expressed brightly on mature neutrophils CD56dim cytotoxic NK cells non-classical and intermediate monocytes absent on eosinophils basophils",
    "cd66b_15": "CD66b CEACAM8 CD15 FUT4 canonical granulocyte neutrophil eosinophil myeloid surface marker high on neutrophils moderate on eosinophils absent on lymphocytes basophils",
    "cd11b": "CD11b ITGAM Mac-1 myeloid integrin expressed on neutrophils eosinophils monocytes macrophages NK cells myeloid dendritic cells",
    "cd11c": "CD11c ITGAX myeloid dendritic cell and monocyte integrin expressed on cDC1 cDC2 monocytes neutrophils absent on pDC lymphocytes",
    "cd123": "CD123 IL3RA interleukin-3 receptor alpha high on human basophils HLA-DR-negative and plasmacytoid dendritic cells pDC HLA-DR-positive in whole blood and PBMC",
    "cd1c": "CD1c BDCA-1 conventional myeloid dendritic cell subset cDC2 lineage marker HLA-DR+ CD11c+",
    "cd141": "CD141 THBD BDCA-3 conventional cross-presenting dendritic cell subset cDC1 lineage marker",
    "cd303_304": "CD303 CLEC4C BDCA-2 CD304 NRP1 BDCA-4 canonical plasmacytoid dendritic cell pDC specific markers",
    "cd33": "CD33 SIGLEC3 pan-myeloid lineage marker high on monocytes myeloid dendritic cells moderate on granulocytes basophils",
    "cd34": "CD34 hematopoietic stem and progenitor cell HSPC marker expressed on bone marrow and circulating stem blasts",
    "cd235a": "CD235a GYPA glycophorin A erythrocyte red blood cell marker absent on leukocytes",
    "cd45ra": "CD45RA naive T cell and terminal effector TEMRA CD45 isoform expressed on naive CD4 CD8 T cells TEMRA and B cells",
    "cd45ro": "CD45RO memory T cell isoform expressed on central memory Tcm and effector memory Tem lymphocytes",
    "ccr7": "CCR7 CD197 lymph node homing chemokine receptor expressed on naive and central memory Tcm T cells absent on effector memory Tem and TEMRA",
    "cd27": "CD27 TNFRSF7 costimulatory receptor expressed on naive central memory T cells and memory B cells plasmablasts lost on senescent TEMRA",
    "cd28": "CD28 T cell costimulatory receptor expressed on naive central early effector memory T cells lost on late senescent CD8 TEMRA",
    "cd25": "CD25 IL2RA interleukin-2 receptor alpha high on CD4 regulatory T cells Treg CD127low FoxP3+ and activated T lymphocytes",
    "cd127": "CD127 IL7R interleukin-7 receptor alpha expressed on conventional naive memory T cells low or negative on CD4+ CD25high Treg",
    "foxp3": "FOXP3 master transcription factor of CD4+ CD25+ CD127low regulatory T cells Treg",
    "tcrgd": "TCR gamma delta unconventional T lymphocyte receptor expressed on Vd1 and Vd2 gamma-delta T cells",
    "cd38": "CD38 cyclic ADP ribose hydrolase activation marker very high on plasmablasts plasma cells transitional B cells positive on basophils CD123+ CCR3+ and activated T NK monocytes",
    "igd": "IgD immunoglobulin D surface BCR expressed on naive unswitched B cells and unswitched memory B cells absent on class-switched memory B cells",
    "igm": "IgM immunoglobulin M surface BCR expressed on naive marginal zone and unswitched memory B cells",
    "cd24": "CD24 GPI-anchored glycoprotein high on transitional B cells CD24high CD38high mature B cells neutrophils and eosinophils",
    "cxcr5": "CXCR5 CD185 follicle homing chemokine receptor defining circulating follicular helper T cells cTfh and B cells",
    "cxcr3": "CXCR3 CD183 Th1 and cytotoxic effector homing chemokine receptor expressed on Th1 helper T cells and effector CD8 T cells",
    "ccr6": "CCR6 CD196 Th17 mucosal homing chemokine receptor defining Th17 helper T cells and memory B cells",
    "ccr5": "CCR5 CD195 inflammatory chemokine receptor expressed on Th1 effector memory T cells and monocytes",
    "pd1": "PD-1 PDCD1 CD279 inhibitory immune checkpoint receptor expressed on exhausted T cells Tex Tpex cTfh and activated T cells",
    "cd57": "CD57 B3GAT1 terminal differentiation senescence marker on senescent CD8 TEMRA and mature adaptive NK cells",
    "cd69": "CD69 early lymphocyte activation and tissue-resident memory Trm marker on activated T NK B cells",
    "cd103": "CD103 ITGAE epithelial tissue-resident memory CD8 Trm integrin marker",
    "cd137": "CD137 TNFRSF9 4-1BB activation-induced costimulatory receptor on antigen-stimulated T cells",
    "cd86": "CD86 B7-2 antigen presenting cell costimulatory ligand on monocytes dendritic cells and activated B cells",
    "cd107a": "CD107a LAMP1 degranulation cytotoxic vesicle marker on degranulating CD8 T cells NK cells and basophils",
    "ifng": "IFN-gamma IFNG intracellular Th1 and cytotoxic effector cytokine produced by Th1 CD8 T and NK cells",
    "il17a": "IL-17A intracellular cytokine defining Th17 polarized CD4 helper T cells",
    "ki67": "Ki-67 MKI67 nuclear proliferation marker expressed in actively dividing cycling leukocytes",
    "tnfa": "TNF-alpha TNFA pro-inflammatory intracellular cytokine produced by effector T cells monocytes NK",
    "il2": "IL-2 interleukin-2 intracellular cytokine produced by naive and central memory helper T cells",
    "gzmb": "Granzyme B GZMB cytotoxic serine protease expressed in cytotoxic CD8 TEMRA and CD56dim NK cells",
    "prf1": "Perforin PRF1 cytolytic pore-forming protein in cytotoxic CD8 effector T cells and CD56dim NK cells",
    "cd154": "CD154 CD40L activation ligand expressed on antigen-activated CD4 helper T cells and cTfh",
    "cd161": "CD161 KLRB1 C-type lectin receptor high on MAIT cells CD3+ Va7.2+ Th17 and NK cells",
    "siglec8": "Siglec-8 SIGLEC8 eosinophil and basophil granulocyte specific inhibitory receptor co-expressed with CCR3 CRTH2 on human whole blood eosinophils SSC-high CD16-negative and basophils",
    "ccr3": "CCR3 CD193 eotaxin chemokine receptor canonical whole-blood eosinophil SSC-high CD16-negative and basophil SSC-low CD123+ CD38+ granulocyte marker functionally linked to Siglec-8 CRTH2 FcER1a",
    "fcer1a": "FcER1a FCER1A high-affinity IgE receptor canonical human whole-blood basophil CD123+ HLA-DR- CCR3+ and mast cell marker",
    "cd117": "CD117 KIT stem cell factor receptor expressed on mast cells hematopoietic progenitors CD34+ and ILC",
    "crth2": "CRTH2 PTGDR2 CD294 prostaglandin D2 receptor expressed on human whole-blood eosinophils basophils CCR3+ Siglec-8+ Th2 helper T cells and ILC2",
    "cd10": "CD10 MME neprilysin mature neutrophil granulocyte marker distinguishing mature neutrophils from immature granulocytes and transitional B cells",
    "cd13": "CD13 ANPEP aminopeptidase N myeloid granulocyte monocyte basophil neutrophil eosinophil marker",
    "cd64": "CD64 FCGR1A high-affinity Fc gamma receptor I high on monocytes and activated neutrophils",
    "cd32": "CD32 FCGR2 Fc gamma receptor II expressed on monocytes neutrophils eosinophils basophils and B cells",
    "cd163": "CD163 hemoglobin scavenger receptor on classical monocytes and M2 macrophages",
    "cd206": "CD206 MRC1 mannose receptor on tissue macrophages and dendritic cells",
    "cd169": "CD169 SIGLEC1 sialoadhesin interferon-induced monocyte and macrophage activation marker",
    "cd80": "CD80 B7-1 costimulatory molecule on activated B cells dendritic cells and monocytes",
    "cd40": "CD40 TNFRSF5 costimulatory receptor on B cells dendritic cells and monocytes",
    "cd11a": "CD11a ITGAL LFA-1 pan-leukocyte adhesion integrin expressed on all white blood cells",
    "cd18": "CD18 ITGB2 beta-2 pan-leukocyte integrin expressed on all white blood cells granulocytes monocytes lymphocytes",
    "tigit": "TIGIT inhibitory checkpoint receptor on exhausted T cells Treg and NK cells",
    "tim3": "TIM-3 HAVCR2 inhibitory checkpoint receptor on terminally exhausted CD8 T cells NK cells and monocytes",
    "lag3": "LAG-3 CD223 inhibitory checkpoint receptor on exhausted and activated T cells",
    "ctla4": "CTLA-4 CD152 inhibitory checkpoint receptor high on regulatory T cells Treg and exhausted T cells",
    "icos": "ICOS CD278 inducible T cell costimulator high on follicular helper T cells cTfh and activated Treg",
    "ox40": "OX40 CD134 TNFRSF4 activation costimulatory receptor on activated CD4 T cells and Treg",
    "cd39": "CD39 ENTPD1 ectonucleotidase on effector Treg and terminally exhausted CD8 T cells",
    "cd73": "CD73 NT5E ecto-5-nucleotidase on naive CD8 T cells memory B cells and progenitor lymphocytes",
    "cd95": "CD95 FAS death receptor expressed on stem memory and memory T and B lymphocytes",
    "klrg1": "KLRG1 terminal effector senescence inhibitory receptor on CD8 TEMRA and mature NK cells",
    "cd2": "CD2 LFA-2 pan-T and NK lymphocyte adhesion receptor expressed on T cells and CD3-negative CD56+ NK cells",
    "cd5": "CD5 pan-T lymphocyte and B1 B cell surface glycoprotein absent on NK cells and granulocytes",
    "cd7": "CD7 pan-T and NK lymphocyte early differentiation marker absent on B cells and myeloid cells",
    "cd160": "CD160 inhibitory NK and cytotoxic CD8 T cell receptor",
    "cd244": "CD244 2B4 SLAM family receptor on NK cells and effector cytotoxic CD8 T cells",
    "cd226": "CD226 DNAM-1 activating adhesion receptor on NK cells T cells and monocytes",
    "tcf1": "TCF1 TCF7 stemness transcription factor in naive T cells and progenitor exhausted CD8 Tpex",
    "tox": "TOX master transcription factor of terminally exhausted CD8 Tex lymphocytes",
    "eomes": "Eomesodermin EOMES cytotoxic effector transcription factor in CD8 T cells and NK cells",
    "tbet": "T-bet TBX21 Th1 and cytotoxic effector transcription factor in Th1 CD8 T and NK cells",
    "gata3": "GATA3 master transcription factor of Th2 CD4 helper T cells and ILC2",
    "rorgt": "RORgt RORC master transcription factor of Th17 CD4 helper T cells and ILC3",
    "helios": "Helios IKZF2 transcription factor enriched in thymic regulatory T cells Treg",
    "bcl6": "BCL6 master transcription factor of follicular helper T cells Tfh and germinal center B cells",
    "il4": "IL-4 interleukin-4 Th2 intracellular cytokine produced by Th2 helper T cells and basophils",
    "il10": "IL-10 immunoregulatory intracellular cytokine produced by Treg Tr1 and regulatory monocytes",
    "il21": "IL-21 follicular helper Tfh intracellular cytokine supporting B cell maturation",
    "gmcsf": "GM-CSF CSF2 pro-inflammatory effector T cell cytokine",
    "ccr4": "CCR4 CD194 chemokine receptor expressed on Th2 helper T cells and skin-homing Treg",
    "ccr10": "CCR10 skin-homing chemokine receptor on Th22 memory T cells and IgA plasmablasts",
    "cxcr6": "CXCR6 CD186 tissue-resident memory and effector T cell chemokine receptor",
    "cx3cr1": "CX3CR1 fractalkine receptor on cytotoxic effector CD8 T cells NK cells and non-classical CD16+ monocytes",
    "cla": "CLA cutaneous lymphocyte antigen skin-homing memory T cell marker",
    "itgb7": "Integrin beta-7 ITGB7 gut-homing memory T and B lymphocyte receptor",
    "cd49a": "CD49a ITGA1 tissue-resident memory T and NK cell integrin",
    "cd49d": "CD49d ITGA4 VLA-4 alpha-4 integrin expressed on lymphocytes monocytes eosinophils basophils absent on mature neutrophils",
    "tcr_va7_2": "TCR Valpha7.2 TRAV1-2 canonical mucosal-associated invariant T MAIT cell receptor CD3+ CD161high",
    "tcr_va24": "TCR Valpha24-Jalpha18 canonical invariant NKT iNKT cell receptor",
    "tcr_vd1": "TCR Vdelta1 tissue-enriched gamma-delta T cell subset receptor",
    "tcr_vd2": "TCR Vdelta2 peripheral blood circulating gamma-delta T cell subset receptor",
    "nkg2a": "NKG2A CD159a KLRC1 inhibitory NK receptor high on CD56bright NK cells",
    "nkg2c": "NKG2C CD159c KLRC2 activating NK receptor defining adaptive CMV-driven NK cells",
    "nkg2d": "NKG2D CD314 KLRK1 activating cytotoxicity receptor on NK cells and CD8 T cells",
    "nkp46": "NKp46 NCR1 CD335 canonical natural killer NK cell activating receptor",
    "nkp30": "NKp30 NCR3 CD337 natural killer NK cell activating receptor",
    "kir2dl": "KIR2DL CD158 killer immunoglobulin-like receptor on mature licensed CD56dim NK cells",
    "cd138": "CD138 SDC1 syndecan-1 canonical plasma cell marker",
    "bcma": "BCMA TNFRSF17 CD269 mature plasma cell and plasmablast survival receptor",
    "cd21": "CD21 CR2 complement receptor 2 on naive mature B cells downregulated on atypical CD21low B cells",
    "cd23": "CD23 FCER2 low-affinity IgE receptor on naive mature B cells and eosinophils",
    "cd1d": "CD1d lipid antigen-presenting molecule on marginal zone B cells monocytes and dendritic cells",
    "cd90": "CD90 THY1 hematopoietic stem cell progenitor marker",
    "flt3": "FLT3 CD135 cytokine receptor on hematopoietic progenitors and dendritic cell precursors",
    "cd71": "CD71 TFRC transferrin receptor proliferation and erythroid precursor marker",
    "cd41": "CD41 ITGA2B platelet and megakaryocyte marker",
    "cd61": "CD61 ITGB3 platelet and megakaryocyte integrin",
    "st2": "ST2 IL1RL1 IL-33 receptor on basophils eosinophils mast cells Th2 and ILC2",
    "nkp44": "NKp44 NCR2 CD336 activated NK cell and ILC3 receptor",
}


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model_name = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    used_hf = False
    raw_emb: np.ndarray

    try:
        from transformers import AutoModel, AutoTokenizer

        print(f"[r2 semantic] Loading {model_name}...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_name)
        lm = AutoModel.from_pretrained(model_name)
        lm.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        lm = lm.to(device)

        texts: List[str] = []
        for mid in range(N_CANONICAL_V12):
            key = CANONICAL_ANTIGENS_V12[mid]
            texts.append(ANTIGEN_BIO_DESCRIPTIONS.get(key, f"Human leukocyte immunology surface marker {key}"))

        vecs = []
        with torch.no_grad():
            for st in range(0, len(texts), 32):
                enc = tok(texts[st : st + 32], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
                out = lm(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                pooled = torch.nn.functional.normalize(pooled, dim=-1)
                vecs.append(pooled.cpu().numpy())
        raw_emb = np.concatenate(vecs, axis=0).astype(np.float32)
        used_hf = True
        print(f"[r2 semantic] Encoded 128 canonical antigens with {model_name}: shape={raw_emb.shape}", flush=True)
    except Exception as ex:
        print(f"[WARN] Could not load HF BiomedBERT ({ex}); falling back to deterministic bio-prior SVD basis", flush=True)
        raw_emb = MARKER_BIO_PRIORS_V12[:N_CANONICAL_V12].astype(np.float32)

    mean_v = raw_emb.mean(axis=0, keepdims=True)
    centered = raw_emb - mean_v
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    out_dim = 64
    k_take = min(out_dim, vt.shape[0])
    basis = vt[:k_take].T
    proj_128 = centered @ basis
    if k_take < out_dim:
        proj_128 = np.pad(proj_128, ((0, 0), (0, out_dim - k_take)))

    norms = np.linalg.norm(proj_128, axis=1, keepdims=True)
    proj_128 = proj_128 / np.maximum(norms, 1e-6)

    sem_table = np.zeros((V12_VOCAB_SIZE + 1, out_dim), dtype=np.float32)
    sem_table[:N_CANONICAL_V12] = proj_128
    rng = np.random.default_rng(2026)
    hash_proto = rng.normal(0.0, 1.0, size=(N_HASH_BUCKETS_V12, out_dim)).astype(np.float32)
    hash_proto /= np.maximum(np.linalg.norm(hash_proto, axis=1, keepdims=True), 1e-6)
    sem_table[N_CANONICAL_V12:V12_VOCAB_SIZE] = 0.25 * hash_proto
    sem_table[PAD_TOKEN_ID_V12] = 0.0

    def _cos(a: str, b: str) -> float:
        ia = [k for k, v in CANONICAL_ANTIGENS_V12.items() if v == a][0]
        ib = [k for k, v in CANONICAL_ANTIGENS_V12.items() if v == b][0]
        return float(np.dot(sem_table[ia], sem_table[ib]))

    sims = {
        "ccr3_vs_siglec8": round(_cos("ccr3", "siglec8"), 4),
        "ccr3_vs_crth2": round(_cos("ccr3", "crth2"), 4),
        "ccr3_vs_fcer1a": round(_cos("ccr3", "fcer1a"), 4),
        "fcer1a_vs_cd123": round(_cos("fcer1a", "cd123"), 4),
        "cd19_vs_cd20": round(_cos("cd19", "cd20"), 4),
        "cd3_vs_cd19": round(_cos("cd3", "cd19"), 4),
        "cd56_vs_nkp46": round(_cos("cd56", "nkp46"), 4),
    }
    print(f"[r2 semantic] Biological cosine sanity checks: {json.dumps(sims)}", flush=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": model_name if used_hf else "bio_prior_svd_fallback",
        "used_biomedbert": used_hf,
        "sem_dim": out_dim,
        "semantic_table": torch.from_numpy(sem_table),
        "pca_mean": torch.from_numpy(mean_v.astype(np.float32)),
        "pca_basis": torch.from_numpy(basis.astype(np.float32)),
        "cosine_sanity_checks": sims,
    }
    torch.save(payload, OUT_PATH)
    print(f"[PASS] Saved semantic marker embeddings -> {OUT_PATH} (shape={tuple(sem_table.shape)})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
