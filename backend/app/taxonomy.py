"""Taxonomy loader and deterministic pose/shot-scale ranking from shared-spec."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app.models import AnchorBox, ShotScale, SubjectCategory


@dataclass(frozen=True)
class PoseSpec:
    """Single pose definition from `taxonomy_v1.json`."""

    pose_id: str
    index: int
    category: SubjectCategory
    shot_scale: ShotScale
    display_name_vi: str
    ideal_zoom_range: tuple[float, float]
    ideal_pitch_range_deg: tuple[float, float]
    compatible_scenes: frozenset[str]
    default_anchor: AnchorBox


class TaxonomyRegistry:
    """Loaded `taxonomy_v1.json` metadata and helper selectors."""

    def __init__(self, taxonomy_path: Path) -> None:
        raw = json.loads(taxonomy_path.read_text(encoding="utf-8"))
        self.scene_classes: tuple[str, ...] = tuple(raw["scene_classes"])
        self.scene_set: frozenset[str] = frozenset(self.scene_classes)
        self.shot_scales: tuple[str, ...] = tuple(raw["shot_scales"].keys())
        self.filters: tuple[str, ...] = tuple(raw["filters"])

        poses: list[PoseSpec] = []
        for item in raw["poses"]:
            anchor_raw = item["default_anchor"]
            poses.append(
                PoseSpec(
                    pose_id=item["id"],
                    index=int(item["index"]),
                    category=item["category"],
                    shot_scale=item["shot_scale"],
                    display_name_vi=item["display_name_vi"],
                    ideal_zoom_range=(
                        float(item["ideal_zoom_range"][0]),
                        float(item["ideal_zoom_range"][1]),
                    ),
                    ideal_pitch_range_deg=(
                        float(item["ideal_pitch_range_deg"][0]),
                        float(item["ideal_pitch_range_deg"][1]),
                    ),
                    compatible_scenes=frozenset(item["compatible_scenes"]),
                    default_anchor=AnchorBox(
                        cx=float(anchor_raw["cx"]),
                        cy=float(anchor_raw["cy"]),
                        h=float(anchor_raw["h"]),
                    ),
                )
            )
        self.poses: tuple[PoseSpec, ...] = tuple(sorted(poses, key=lambda p: p.index))
        self.pose_by_id: dict[str, PoseSpec] = {p.pose_id: p for p in self.poses}
        self.pose_ids: frozenset[str] = frozenset(self.pose_by_id.keys())

    def infer_shot_scale(self, zoom_ratio: float) -> ShotScale:
        """Map camera zoom ratio to taxonomy shot scale."""
        if zoom_ratio >= 1.65:
            return "PORTRAIT_CLOSEUP"
        if zoom_ratio >= 1.1:
            return "HALF_BODY"
        return "FULL_BODY"

    def infer_subject_group(
        self,
        subject_count: int,
        preferred_category: SubjectCategory | None,
    ) -> SubjectCategory:
        """Resolve effective subject group from user preference or subject count."""
        if preferred_category is not None:
            return preferred_category
        if subject_count >= 3:
            return "CREW"
        if subject_count == 2:
            return "DUO"
        return "HER"

    def rank_poses(
        self,
        *,
        scene_id: str,
        shot_scale: ShotScale,
        subject_group: SubjectCategory,
    ) -> list[str]:
        """Return 3 distinct pose IDs ranked for the scene, shot scale, and subject group."""

        def _score(pose: PoseSpec) -> tuple[int, int, int, int]:
            group_match = 1 if pose.category == subject_group else 0
            scale_match = 1 if pose.shot_scale == shot_scale else 0
            scene_match = 1 if scene_id in pose.compatible_scenes else 0
            return (group_match, scale_match, scene_match, -pose.index)

        ranked = sorted(self.poses, key=_score, reverse=True)
        return [pose.pose_id for pose in ranked[:3]]

    def normalize_top_poses(
        self,
        candidates: list[str] | None,
        *,
        scene_id: str,
        shot_scale: ShotScale,
        subject_group: SubjectCategory,
    ) -> list[str]:
        """Ensure exactly 3 distinct valid pose IDs, padding from deterministic ranking."""
        selected: list[str] = []
        if candidates:
            for pose_id in candidates:
                if pose_id in self.pose_ids and pose_id not in selected:
                    selected.append(pose_id)
                if len(selected) == 3:
                    return selected

        fallback_ranked = self.rank_poses(
            scene_id=scene_id,
            shot_scale=shot_scale,
            subject_group=subject_group,
        )
        for pose_id in fallback_ranked:
            if pose_id not in selected:
                selected.append(pose_id)
            if len(selected) == 3:
                return selected

        for pose in self.poses:
            if pose.pose_id not in selected:
                selected.append(pose.pose_id)
            if len(selected) == 3:
                break
        return selected
