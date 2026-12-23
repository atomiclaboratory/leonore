import re
from typing import Dict, List, Optional, Tuple

CANONICAL_SCATTER_CHANNELS = [
    "FSC-A",
    "FSC-H",
    "FSC-W",
    "SSC-A",
    "SSC-H",
    "SSC-W",
]

DEFAULT_SCATTER_MAP: Dict[str, List[str]] = {
    "FSC-A": [
        "fsc-a", "fsc1-area", "fs-a", "488-fsc-area", "488-fsc-a", "fsc_a", "fsc1_area",
        "fs_a", "fsc-area", "forward scatter-a", "forward scatter area",
        "fs_int_lin", "fs-int-lin", "fs int lin",
        "fs lin", "fs-lin", "fs_lin", "fsc lin", "fsc-lin", "fsc_lin",
        "fs00-a", "fs00_a", "fs00-h", "fs00_h", "fs01-a", "fs01_a", "fsc", "fs", "forward scatter"
    ],
    "FSC-H": [
        "fsc-h", "fsc1-height", "fs-h", "488-fsc-height", "488-fsc-h", "fsc_h", "fsc1_height",
        "fs_h", "fsc-height", "forward scatter-h", "forward scatter height",
        "fs_peak_lin", "fs-peak-lin", "fs peak lin",
        "fs peak", "fs-peak", "fs_peak", "fs00-h", "fs00_h", "fs", "forward scatter"
    ],
    "FSC-W": [
        "fsc-w", "fsc1-width", "fsc-width", "fs-w", "488-fsc-width", "488-fsc-w", "fsc_w",
        "fsc1_width", "fs_w", "forward scatter-w", "forward scatter width",
        "fs_tof_lin", "fs-tof-lin", "fs tof lin",
        "fs00-w", "fs00_w"
    ],
    "SSC-A": [
        "ssc-a", "ssc1-area", "ss-a", "488-ssc-area", "488-ssc-a", "ssc_a", "ssc1_area",
        "ss_a", "ssc-area", "side scatter-a", "side scatter area",
        "ss_int_lin", "ss-int-lin", "ss int lin",
        "ss log", "ss-log", "ss_log", "ssc log", "ssc-log", "ssc_log",
        "ss lin", "ss-lin", "ss_lin", "ssc lin", "ssc-lin", "ssc_lin",
        "ss01-a", "ss01_a", "ss01-h", "ss01_h", "ss02-a", "ss02_a", "ssc", "ss", "side scatter",
        "ssc2-area", "ssc3-area", "ssc2_area", "ssc3_area"
    ],
    "SSC-H": [
        "ssc-h", "ssc1-height", "ss-h", "488-ssc-height", "488-ssc-h", "ssc_h", "ssc1_height",
        "ss_h", "ssc-height", "side scatter-h", "side scatter height",
        "ss_peak_lin", "ss-peak-lin", "ss peak lin",
        "ss peak", "ss-peak", "ss_peak", "ss01-h", "ss01_h", "ss02-h", "ss02_h", "ss", "side scatter",
        "ssc2-height", "ssc3-height", "ssc2_height", "ssc3_height"
    ],
    "SSC-W": [
        "ssc-w", "ssc1-width", "ssc-width", "ss-w", "488-ssc-width", "488-ssc-w", "ssc_w",
        "ssc1_width", "ss_w", "side scatter-w", "side scatter width",
        "ss_tof_lin", "ss-tof-lin", "ss tof lin",
        "ss01-w", "ss01_w", "ss02-w", "ss02_w",
        "ssc2-width", "ssc3-width", "ssc2_width", "ssc3_width"
    ],
}


class ChannelMapper:

    def __init__(self, mapping_dict: Optional[Dict[str, List[str]]] = None):
        self.mapping = mapping_dict or DEFAULT_SCATTER_MAP
        self.canonical_channels = CANONICAL_SCATTER_CHANNELS
        self.priority_lookup = self._build_priority_lookup()

    @staticmethod
    def sanitize(name: str) -> str:
        s = name.strip().lower()
        for ch in ["/", "`", " ", ":", ";", "."]:
            s = s.replace(ch, "_")
        s = re.sub(r"_+", "_", s)
        return s

    def _build_priority_lookup(self) -> Dict[str, Tuple[str, int]]:
        lookup = {}
        for canonical, synonyms in self.mapping.items():
            for rank, syn in enumerate(synonyms):
                sanitized = self.sanitize(syn)
                lookup[sanitized] = (canonical, rank)
                lookup[sanitized.replace("_", "-")] = (canonical, rank)
                lookup[sanitized.replace("-", "_")] = (canonical, rank)
        return lookup

    def map_channel(self, raw_name: str) -> Optional[str]:
        sanitized = self.sanitize(raw_name)
        if sanitized in self.priority_lookup:
            return self.priority_lookup[sanitized][0]
        no_punct = sanitized.replace("-", "").replace("_", "")
        for syn, (canon, _) in self.priority_lookup.items():
            if syn.replace("-", "").replace("_", "") == no_punct:
                return canon
        return None

    def map_scatter_channels(
        self, channel_names: List[str]
    ) -> Dict[str, int]:
        best_matches: Dict[str, Tuple[int, int]] = {}

        for col_idx, raw_name in enumerate(channel_names):
            sanitized = self.sanitize(raw_name)
            if sanitized in self.priority_lookup:
                canon, rank = self.priority_lookup[sanitized]
                if canon not in best_matches or rank < best_matches[canon][1]:
                    best_matches[canon] = (col_idx, rank)
            else:
                no_punct = sanitized.replace("-", "").replace("_", "")
                for syn, (canon, rank) in self.priority_lookup.items():
                    if syn.replace("-", "").replace("_", "") == no_punct:
                        if canon not in best_matches or rank < best_matches[canon][1]:
                            best_matches[canon] = (col_idx, rank)
                        break

        return {canon: col_idx for canon, (col_idx, _) in best_matches.items()}

    def get_canonical_indices(
        self,
        channel_names: List[str],
        allow_5ch: bool = False,
        allow_missing_scatter: bool = False,
    ) -> List[Optional[int]]:
        mapped = self.map_scatter_channels(channel_names)
        indices: List[Optional[int]] = []

        for ch in self.canonical_channels:
            if ch in mapped:
                indices.append(mapped[ch])
            else:
                if (ch == "SSC-W" and allow_5ch) or allow_missing_scatter:
                    indices.append(None)
                else:
                    raise ValueError(
                        f"Missing required canonical scatter channel '{ch}' in channels: {channel_names}. "
                        f"Mapped found: {list(mapped.keys())}"
                    )

        return indices
