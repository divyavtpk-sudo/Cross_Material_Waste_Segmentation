"""Unified material taxonomy mapping between TACO and ZeroWaste datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[2] / "configs" / "taxonomy.json"


class TaxonomyMapper:
    """Maps TACO and ZeroWaste labels to the approved 6-class cross-material taxonomy."""

    def __init__(self, taxonomy_path: str | Path = DEFAULT_TAXONOMY_PATH) -> None:
        self.taxonomy_path = Path(taxonomy_path)
        with self.taxonomy_path.open("r", encoding="utf-8") as f:
            self.spec = json.load(f)

        self.ignore_index: int = int(self.spec.get("ignore_index", 255))
        self.unknown_index: int = int(self.spec.get("unknown_index", 254))
        self.background_index: int = int(self.spec.get("background_index", 5))

        self.classes: list[dict] = sorted(self.spec["unified_classes"], key=lambda c: c["id"])
        self.id_to_name: dict[int, str] = {int(c["id"]): c["name"] for c in self.classes}
        self.name_to_id: dict[str, int] = {c["name"]: int(c["id"]) for c in self.classes}
        self.class_names: list[str] = [c["name"] for c in self.classes]
        self.num_classes: int = len(self.classes)

        unknown_spec = self.spec.get("unknown_class", {})
        self.unknown_name: str = unknown_spec.get("name", "UNKNOWN")
        self.id_to_color: dict[int, tuple[int, int, int]] = {
            int(c["id"]): tuple(c["color"]) for c in self.classes
        }
        self.id_to_color[self.unknown_index] = tuple(unknown_spec.get("color", [255, 0, 255]))
        self.id_to_color[self.ignore_index] = (128, 128, 128)

        # ZeroWaste mapping: raw_id -> unified class ID
        self.zerowaste_meta: dict[int, dict] = {}
        self.zerowaste_id_mapping: dict[int, int] = {}
        for k, v in self.spec.get("zerowaste_id_mapping", {}).items():
            raw_id = int(k)
            target_name = v["name"] if isinstance(v, dict) else str(v)
            self.zerowaste_id_mapping[raw_id] = self.name_to_id.get(target_name, self.ignore_index)
            self.zerowaste_meta[raw_id] = v if isinstance(v, dict) else {"name": target_name}

        # TACO mapping: lowercase category name -> unified class ID + metadata
        self.taco_category_mapping: dict[str, int] = {}
        self.taco_meta: dict[str, dict] = {}
        for cat_name, entry in self.spec.get("taco_category_mapping", {}).items():
            target = entry["target"] if isinstance(entry, dict) else str(entry)
            uid = self.ignore_index if target.lower() == "ignore" else self.name_to_id.get(target, self.ignore_index)
            self.taco_category_mapping[cat_name.strip().lower()] = uid
            self.taco_meta[cat_name.strip()] = entry if isinstance(entry, dict) else {"target": target}

        self._color_lut = self._build_color_lut()

    def _build_color_lut(self) -> np.ndarray:
        lut = np.zeros((256, 3), dtype=np.uint8)
        for cls_id, rgb in self.id_to_color.items():
            if 0 <= cls_id < 256:
                lut[cls_id] = rgb
        return lut

    def _apply_holdout(
        self,
        unified_id: int,
        held_out_classes: Optional[Iterable[int]],
        unknown_as_ignore: bool = False,
    ) -> int:
        if unified_id == self.ignore_index:
            return self.ignore_index
        if held_out_classes and unified_id in set(held_out_classes):
            return self.ignore_index if unknown_as_ignore else self.unknown_index
        return unified_id

    def map_taco_category(
        self,
        category_name: str,
        supercategory_name: Optional[str] = None,
        held_out_classes: Optional[Iterable[int]] = None,
        unknown_as_ignore: bool = False,
    ) -> int:
        """Map a TACO category name to a unified class ID (or ignore_index=255)."""
        cat_key = category_name.strip().lower()
        uid = self.taco_category_mapping.get(cat_key, self.ignore_index)
        return self._apply_holdout(uid, held_out_classes, unknown_as_ignore=unknown_as_ignore)

    def map_zerowaste_id(
        self,
        raw_id: int,
        held_out_classes: Optional[Iterable[int]] = None,
        unknown_as_ignore: bool = False,
    ) -> int:
        """Map a raw ZeroWaste semantic mask ID to a unified class ID."""
        if int(raw_id) == self.ignore_index:
            return self.ignore_index
        uid = self.zerowaste_id_mapping.get(int(raw_id), self.ignore_index)
        return self._apply_holdout(uid, held_out_classes, unknown_as_ignore=unknown_as_ignore)

    def remap_zerowaste_mask(
        self,
        mask: np.ndarray,
        held_out_classes: Optional[Iterable[int]] = None,
        unknown_as_ignore: bool = False,
    ) -> np.ndarray:
        """Vectorized remapping of a ZeroWaste semantic mask array."""
        out = np.full(mask.shape, self.ignore_index, dtype=np.uint8)
        for raw_id in self.zerowaste_id_mapping:
            target_id = self.map_zerowaste_id(
                raw_id,
                held_out_classes=held_out_classes,
                unknown_as_ignore=unknown_as_ignore,
            )
            out[mask == raw_id] = target_id
        return out

    def apply_held_out_classes(
        self,
        unified_mask: np.ndarray,
        held_out_classes: Optional[Iterable[int]] = None,
        unknown_as_ignore: bool = False,
    ) -> np.ndarray:
        """Replace held-out unified class IDs with unknown_index or ignore_index."""
        if not held_out_classes:
            return unified_mask
        replacement = self.ignore_index if unknown_as_ignore else self.unknown_index
        out = unified_mask.copy()
        for cls_id in held_out_classes:
            out[out == int(cls_id)] = replacement
        return out

    def colorize_mask(self, mask: np.ndarray) -> np.ndarray:
        """Convert a 2D class-ID mask (H, W) into an RGB uint8 visualization (H, W, 3)."""
        clipped = np.clip(mask.astype(np.int32), 0, 255)
        return self._color_lut[clipped]

    def build_category_rows(self) -> list[dict]:
        """Generate structured category mapping rows for CSV export and SQLite registration."""
        rows: list[dict] = []
        for cat_name, entry in sorted(self.taco_meta.items()):
            target = entry.get("target", "Ignore")
            cid = self.ignore_index if target == "Ignore" else self.name_to_id.get(target, self.ignore_index)
            rows.append(
                {
                    "original_dataset_name": "TACO",
                    "original_category_name": cat_name,
                    "mapped_material_category": target,
                    "common_class_id": cid,
                    "known_or_held_out": entry.get("status", "ignore"),
                    "mapping_confidence_status": entry.get("confidence", "approved"),
                }
            )
        for raw_id, entry in sorted(self.zerowaste_meta.items()):
            target = entry.get("name", "Ignore")
            cid = self.name_to_id.get(target, self.ignore_index)
            rows.append(
                {
                    "original_dataset_name": "ZeroWaste",
                    "original_category_name": entry.get("original_name", f"class_{raw_id}"),
                    "mapped_material_category": target,
                    "common_class_id": cid,
                    "known_or_held_out": entry.get("status", "known"),
                    "mapping_confidence_status": entry.get("confidence", "approved"),
                }
            )
        return rows

    def export_mapping_csv(self, out_csv: str | Path) -> Path:
        """Write taxonomy_mapping.csv containing all TACO & ZeroWaste mappings."""
        dest = Path(out_csv)
        dest.parent.mkdir(parents=True, exist_ok=True)
        rows = self.build_category_rows()
        fieldnames = [
            "original_dataset_name",
            "original_category_name",
            "mapped_material_category",
            "common_class_id",
            "known_or_held_out",
            "mapping_confidence_status",
        ]
        with dest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return dest
