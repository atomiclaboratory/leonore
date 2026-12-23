import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import yaml

from src.preprocessing.channel_mapper import (
    CANONICAL_SCATTER_CHANNELS,
    ChannelMapper,
)


DEFAULT_PANEL_INVENTORY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "configs",
    "panel_inventory_v4.yaml",
)

KNOWN_COCKTAIL_MARKER_PATTERNS: List[Tuple[str, str]] = [
    ("cd45ra", r"\bcd45ra\b"),
    ("cd45ro", r"\bcd45ro\b"),
    ("cd45", r"\bcd45\b(?!r[ao])"),
    ("cd19", r"\bcd19\b"),
    ("cd20", r"\bcd20\b"),
    ("cd3", r"\bcd3(?:e)?\b"),
    ("cd4", r"\bcd4\b(?!5)"),
    ("cd8", r"\bcd8[ab]?\b"),
    ("cd14", r"\bcd14\b(?!1)"),
    ("cd15", r"\bcd15\b"),
    ("cd16", r"\bcd16\b(?!9)"),
    ("cd56", r"\bcd56\b"),
    ("cd66b", r"\bcd66[abc]?\b"),
    ("cd177", r"\bcd177\b"),
    ("tcr_gd", r"\b(?:tcr[\s_-]*gd|tcr[\s_-]*gammadelta|gd)\b"),
]


@dataclass
class SharedCocktailChannel:
    channel_index: int
    raw_name: str
    canonical_name: str
    constituents: Set[str]
    documented_constituents: bool
    is_pure_lymphoid: bool
    validated_candidate_set_tier3_merged: List[int] = field(default_factory=list)


@dataclass
class ParsedPanelChannels:
    panel_id: str
    study_id: str
    specimen_type: str
    staining_mode: str
    gate_review_status: str
    arcsinh_cofactor: float
    pos_posterior_threshold: float
    neg_posterior_threshold: float
    allow_tissue_cd14_as_blood_monocyte: bool
    nk_cd16_only_allowed: bool
    scatter_assisted_granulocyte: bool
    single_marker_map: Dict[str, int]
    shared_cocktails: List[SharedCocktailChannel]
    intracellular_indices: List[int]
    unparsed_channels: List[str]
    scatter_channels: List[str] = field(default_factory=list)
    has_6ch_scatter: bool = False
    mapped_scatter_channels: Dict[str, int] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        if key == "single_markers":
            return sorted(k for k in self.single_marker_map.keys() if k not in ("viability", "cd19_20"))
        if key == "viability_channels":
            return [self.single_marker_map["viability"]] if "viability" in self.single_marker_map else []
        if key == "scatter_channels":
            return list(self.scatter_channels)
        if key in ("has_6ch_scatter", "has_scatter"):
            return self.has_6ch_scatter
        if key == "mapped_scatter_channels":
            return dict(self.mapped_scatter_channels)
        if key == "dump_channels":
            return [c.raw_name for c in self.shared_cocktails]
        return getattr(self, key, default)


class PanelInventoryResolver:

    def __init__(self, inventory_path: Optional[str] = None):
        self.inventory_path = inventory_path or DEFAULT_PANEL_INVENTORY_PATH
        self.config: Dict[str, Any] = {}
        if os.path.exists(self.inventory_path):
            with open(self.inventory_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
        self.default_gating = self.config.get("default_gating_config", {
            "pos_posterior_threshold": 0.85,
            "neg_posterior_threshold": 0.15,
            "bd_18bit_arcsinh_cofactor": 150.0,
            "attune_20bit_arcsinh_cofactor": 500.0,
        })
        self.panels = self.config.get("panels", {})

    @staticmethod
    def _extract_constituent_markers(desc_lower: str) -> Set[str]:
        found: Set[str] = set()
        compact = re.sub(r"[^a-z0-9]", " ", desc_lower)
        expanded = re.sub(r"(cd\d+[a-z]?)(?=cd\d+)", r"\1 ", desc_lower)
        search_text = f"{desc_lower} {compact} {expanded}"

        for marker_key, pat in KNOWN_COCKTAIL_MARKER_PATTERNS:
            if re.search(pat, search_text):
                found.add(marker_key)
        return found

    @classmethod
    def _is_shared_or_dump_channel(cls, full_channel_str: str) -> Tuple[bool, Set[str], bool]:
        s_low = full_channel_str.lower()
        parts = s_low.split(":", 1)
        pns_part = parts[1] if len(parts) > 1 else parts[0]

        cleaned_pns = re.sub(
            r"\b(?:pe|apc|percp|fitc|bv\d+|v\d+|b\d+|r\d+|g\d+|yl\d+|bl\d+|rl\d+|vl\d+|alexa[\s_-]*fluor[\s_-]*\d+|cy\d+(?:\.\d+)?|h7|efluor[\s_-]*\d+)\b",
            " ",
            pns_part,
        )

        constituents = cls._extract_constituent_markers(cleaned_pns)
        has_dump_keyword = bool(re.search(r"\b(?:dump|lin|lineage)\b", cleaned_pns))

        if len(constituents) >= 2:
            return True, constituents, True
        if has_dump_keyword:
            return True, constituents, len(constituents) > 0
        return False, set(), False

    @staticmethod
    def _build_canonical_cocktail_name(constituents: Set[str], documented: bool, raw_name: str) -> str:
        if not documented or not constituents:
            return "dump_unspecified"
        ordered = sorted(constituents)
        if ordered == ["cd14", "cd20"]:
            return "cocktail_cd14_cd20"
        if ordered == ["cd19", "cd20", "cd3"]:
            return "cocktail_cd3_cd19_cd20"
        return "dump_" + "_".join(ordered)

    def parse_tube_channels(
        self,
        channel_names: List[str],
        study_id: Any = "UNKNOWN",
        file_name: str = "",
    ) -> ParsedPanelChannels:
        if isinstance(study_id, (list, tuple)):
            p_stains = list(study_id)
            combined_channels = []
            for i, nm in enumerate(channel_names):
                st = p_stains[i] if i < len(p_stains) else ""
                combined_channels.append(f"{nm}:{st}" if st else str(nm))
            channel_names = combined_channels
            s_id = str(file_name or "UNKNOWN")
        else:
            s_id = str(study_id or "UNKNOWN")

        shared_cocktails: List[SharedCocktailChannel] = []
        reserved_indices: Set[int] = set()
        intracellular_indices: List[int] = []
        unparsed: List[str] = []
        scatter_channels: List[str] = []

        for idx, ch_str in enumerate(channel_names):
            is_shared, constituents, documented = self._is_shared_or_dump_channel(ch_str)
            if is_shared:
                reserved_indices.add(idx)
                canon_name = self._build_canonical_cocktail_name(constituents, documented, ch_str)
                lymph_only_set = {"cd3", "cd4", "cd8", "cd19", "cd20", "cd56", "tcr_gd"}
                is_pure_lymph = bool(documented and len(constituents) > 0 and constituents.issubset(lymph_only_set))

                val_candidates: List[int] = []
                if canon_name == "cocktail_cd3_cd19_cd20":
                    val_candidates = [0, 1]
                elif canon_name == "cocktail_cd14_cd20":
                    val_candidates = [1, 3]
                elif is_pure_lymph:
                    val_candidates = [0, 1, 2]

                shared_cocktails.append(
                    SharedCocktailChannel(
                        channel_index=idx,
                        raw_name=ch_str,
                        canonical_name=canon_name,
                        constituents=constituents,
                        documented_constituents=documented,
                        is_pure_lymphoid=is_pure_lymph,
                        validated_candidate_set_tier3_merged=val_candidates,
                    )
                )

        single_marker_map: Dict[str, int] = {}
        single_patterns: List[Tuple[str, str]] = [
            ("viability", r"(?:live\s*dead|l\s*d\b|viability|viab|zombie|7\s*aad|7aad|propidium|\bpi\b|\bdapi\b|sytox|ghost|fixable\s*aqua|\baqua\b|\ba430\b|fixable\s*red|draq7)"),
            ("cd45ra", r"\bcd45ra\b"),
            ("cd45", r"\bcd45\b(?!r[ao])"),
            ("cd3", r"\bcd3(?:e)?\b"),
            ("cd4", r"\bcd4\b(?!5)"),
            ("cd8", r"\bcd8[ab]?\b"),
            ("cd19", r"\bcd19\b"),
            ("cd20", r"\bcd20\b"),
            ("cd56", r"\bcd56\b|\bncam\b"),
            ("cd16", r"\bcd16\b(?!9)"),
            ("cd14", r"\bcd14\b(?!1)"),
            ("cd66b", r"\bcd66[abc]?\b"),
            ("cd15", r"\bcd15\b"),
            ("hladr", r"\bhla\s*dr\b|\bhladr\b"),
            ("tcr_gd", r"\b(?:tcr\s*gd|tcr\s*gammadelta|gd)\b"),
            ("erythroid_cd235a", r"\bcd235a?\b|\bglycophorin"),
            ("stromal_cd90", r"\bcd90\b|\bthy1\b"),
            ("stromal_pdpn", r"\bpdpn\b|\bpodoplanin\b"),
            ("stromal_cd31", r"\bcd31\b|\bpecam\b"),
        ]
        intracellular_pat = r"\b(?:ki\s*67|tnfa|ifng|il\s*2|irf5|foxp3|granzyme|perforin)\b"

        for idx, ch_str in enumerate(channel_names):
            s_low = ch_str.lower()
            if any(sc in s_low for sc in ("fsc", "ssc", "forward scatter", "side scatter")):
                scatter_channels.append(ch_str)
                continue
            if idx in reserved_indices:
                continue
            if any(sc in s_low for sc in ("time", "width")):
                continue
            s_norm = re.sub(r"[_\-/+:,()\[\]]+", " ", s_low)
            if re.search(intracellular_pat, s_norm):
                intracellular_indices.append(idx)

            matched = False
            for marker_key, pat in single_patterns:
                if marker_key not in single_marker_map and re.search(pat, s_norm):
                    single_marker_map[marker_key] = idx
                    matched = True
                    break
            if not matched:
                unparsed.append(ch_str)

        if "cd19" in single_marker_map:
            single_marker_map["cd19_20"] = single_marker_map["cd19"]
        elif "cd20" in single_marker_map:
            single_marker_map["cd19_20"] = single_marker_map["cd20"]

        panel_id, panel_cfg = self._match_panel_config(s_id, single_marker_map, shared_cocktails, channel_names)

        is_attune = any(re.search(r"\b(?:bl|vl|yl|rl)\d+-a\b", c.lower()) for c in channel_names)
        default_cofactor = (
            float(self.default_gating.get("attune_20bit_arcsinh_cofactor", 500.0))
            if is_attune
            else float(self.default_gating.get("bd_18bit_arcsinh_cofactor", 150.0))
        )
        cofactor = float(panel_cfg.get("arcsinh_cofactor", default_cofactor))

        specimen_type = str(panel_cfg.get("specimen_type", "peripheral_blood_or_pbmc"))
        if any(t in s_id.upper() for t in ("SDY1290", "SDY998")):
            specimen_type = "dissociated_solid_tissue"
        elif "SDY1256" in s_id.upper():
            specimen_type = "whole_blood_lyse_no_wash"

        allow_tissue_cd14 = bool(
            panel_cfg.get(
                "allow_tissue_cd14_as_blood_monocyte",
                specimen_type != "dissociated_solid_tissue",
            )
        )

        has_gran_marker = ("cd66b" in single_marker_map) or ("cd15" in single_marker_map)
        default_nk_cd16_allowed = (specimen_type == "peripheral_blood_or_pbmc") or has_gran_marker
        if "SDY1256" in s_id.upper():
            default_nk_cd16_allowed = False
        nk_cd16_only_allowed = bool(panel_cfg.get("nk_cd16_only_allowed", default_nk_cd16_allowed))

        scatter_assisted_gran = bool(
            panel_cfg.get("scatter_assisted_granulocyte", "SDY1256" in s_id.upper())
        )

        mapper = ChannelMapper()
        clean_names = [c.split(":", 1)[0] for c in channel_names]
        mapped_scatter = mapper.map_scatter_channels(clean_names)
        if len(mapped_scatter) < 6:
            alt_names = [
                c.split(":", 1)[1] if ":" in c and c.split(":", 1)[1] else c.split(":", 1)[0]
                for c in channel_names
            ]
            alt_mapped = mapper.map_scatter_channels(alt_names)
            for k, v in alt_mapped.items():
                if k not in mapped_scatter:
                    mapped_scatter[k] = v
        has_6ch_scatter = (len(mapped_scatter) == 6)

        return ParsedPanelChannels(
            panel_id=panel_id,
            study_id=s_id,
            specimen_type=specimen_type,
            staining_mode=str(panel_cfg.get("staining_mode", "surface")),
            gate_review_status=str(panel_cfg.get("gate_review_status", "provisional")),
            arcsinh_cofactor=cofactor,
            pos_posterior_threshold=float(self.default_gating.get("pos_posterior_threshold", 0.85)),
            neg_posterior_threshold=float(self.default_gating.get("neg_posterior_threshold", 0.15)),
            allow_tissue_cd14_as_blood_monocyte=allow_tissue_cd14,
            nk_cd16_only_allowed=nk_cd16_only_allowed,
            scatter_assisted_granulocyte=scatter_assisted_gran,
            single_marker_map=single_marker_map,
            shared_cocktails=shared_cocktails,
            intracellular_indices=intracellular_indices,
            unparsed_channels=unparsed,
            scatter_channels=scatter_channels,
            has_6ch_scatter=has_6ch_scatter,
            mapped_scatter_channels=mapped_scatter,
        )

    def compute_tube_eligibility(
        self,
        parsed: ParsedPanelChannels,
        study_id: str = "UNKNOWN",
    ) -> Dict[str, Any]:
        sm = parsed.single_marker_map
        has_6ch_scatter = getattr(parsed, "has_6ch_scatter", False)
        if not has_6ch_scatter and hasattr(parsed, "scatter_channels") and parsed.scatter_channels:
            clean_scat = [c.split(":", 1)[0] for c in parsed.scatter_channels]
            mapped = ChannelMapper().map_scatter_channels(clean_scat)
            has_6ch_scatter = (len(mapped) == 6)
        has_scatter = bool(has_6ch_scatter)
        has_viab = "viability" in sm
        has_cd3 = "cd3" in sm
        has_cd4 = "cd4" in sm
        has_cd8 = "cd8" in sm
        has_b = ("cd19" in sm) or ("cd20" in sm) or ("cd19_20" in sm)
        has_nk = ("cd56" in sm) or ("cd16" in sm and parsed.nk_cd16_only_allowed)
        has_mono = ("cd14" in sm) and parsed.allow_tissue_cd14_as_blood_monocyte
        has_gran = ("cd66b" in sm) or ("cd15" in sm) or parsed.scatter_assisted_granulocyte

        t3_fine_mask = [
            bool(has_scatter and has_cd3 and has_cd4),
            bool(has_scatter and has_cd3 and has_cd8),
            bool(has_scatter and has_cd3 and (has_cd4 or has_cd8)),
            bool(has_scatter and has_b),
            bool(has_scatter and has_nk),
            bool(has_scatter and has_gran),
            bool(has_scatter and has_mono),
            bool(has_scatter and sum([has_cd3, has_b, has_nk, has_mono]) >= 2),
        ]
        t3_parent_mask = [
            bool(has_scatter and has_cd3),
            bool(has_scatter and has_b),
            bool(has_scatter and has_nk),
            bool(has_scatter and has_mono),
            bool(has_scatter and (has_gran or sum([has_cd3, has_b, has_nk, has_mono]) >= 2)),
        ]
        tier1_qc_eligible = bool(has_scatter and has_viab)
        tier2_lineage_eligible = bool(has_scatter and sum([has_cd3, has_b, has_nk, has_mono]) >= 2)
        return {
            "has_scatter": bool(has_scatter),
            "has_6ch_scatter": bool(has_scatter),
            "tier1_qc_eligible": tier1_qc_eligible,
            "tier2_lineage_eligible": tier2_lineage_eligible,
            "tier3_parent_eligible_mask": t3_parent_mask,
            "tier3_fine_eligible_mask": t3_fine_mask,
        }

    def _match_panel_config(
        self,
        study_id: str,
        single_marker_map: Dict[str, int],
        shared_cocktails: List[SharedCocktailChannel],
        channel_names: List[str],
    ) -> Tuple[str, Dict[str, Any]]:
        if len(channel_names) == 0:
            return "scatter_only", {}

        s_upper = study_id.upper()
        cocktail_names = {c.canonical_name for c in shared_cocktails}

        if "SDY1086" in s_upper:
            if "cocktail_cd14_cd20" in cocktail_names or "cd4" in single_marker_map:
                return "SDY1086_TFH_v1", self.panels.get("SDY1086_TFH_v1", {})
            return "SDY1086_PB_v1", self.panels.get("SDY1086_PB_v1", {})

        if "SDY1290" in s_upper:
            if "cd15" in single_marker_map:
                return "SDY1290_M2_Gran_BM", self.panels.get("SDY1290_M2_Gran_BM", {})
            return "SDY1290_M1_DC_Dump", self.panels.get("SDY1290_M1_DC_Dump", {})

        if "5523274" in s_upper:
            if "cd19" in single_marker_map or "cd14" in single_marker_map:
                return "ZEN5523274_Full_v1", self.panels.get("ZEN5523274_Full_v1", {})
            return "ZEN5523274_TAct_v1", self.panels.get("ZEN5523274_TAct_v1", {})

        for pid, pcfg in self.panels.items():
            for cand_sid in pcfg.get("study_ids", []):
                if cand_sid.upper() in s_upper or s_upper in cand_sid.upper():
                    return pid, pcfg

        sorted_markers = "_".join(sorted(k for k in single_marker_map.keys() if k != "cd19_20"))
        return f"PANEL_{s_upper}_{sorted_markers or 'UNMAPPED'}", {}

    def compute_disaggregated_accounting(
        self,
        raw_events: int,
        valid_scatter_events: int,
        tier1_qc_events: int,
        tier2_lineage_events: int,
        tier3_merged_events: int,
        tier3_fine_events: int,
        candidate_set_events: int = 0,
    ) -> Dict[str, int]:
        return compute_disaggregated_event_accounting(
            raw_events=raw_events,
            valid_scatter_events=valid_scatter_events,
            tier1_qc_events=tier1_qc_events,
            tier2_lineage_events=tier2_lineage_events,
            tier3_merged_events=tier3_merged_events,
            tier3_fine_events=tier3_fine_events,
            candidate_set_events=candidate_set_events,
        )


def compute_disaggregated_event_accounting(
    raw_events: int,
    valid_scatter_events: int,
    tier1_qc_events: int,
    tier2_lineage_events: int,
    tier3_merged_events: int,
    tier3_fine_events: int,
    candidate_set_events: int = 0,
) -> Dict[str, int]:
    ssl_valid = min(raw_events, max(0, valid_scatter_events))
    t1 = min(ssl_valid, max(0, tier1_qc_events))
    t2 = min(ssl_valid, max(0, tier2_lineage_events))
    t3m = min(ssl_valid, max(0, tier3_merged_events))
    t3f = min(ssl_valid, max(0, tier3_fine_events))
    cand = max(0, candidate_set_events)
    unresolved = max(0, raw_events - ssl_valid)

    return {
        "raw_events": raw_events,
        "valid_scatter_events": ssl_valid,
        "ssl_eligible_scatter_events": ssl_valid,
        "ssl_valid_scatter_events": ssl_valid,
        "tier1_qc_supervised_events": t1,
        "tier2_lineage_supervised_events": t2,
        "tier3_merged_supervised_events": t3m,
        "tier3_fine_supervised_events": t3f,
        "valid_candidate_set_events": cand,
        "candidate_set_events": cand,
        "unresolved_excluded_events": unresolved,
    }
