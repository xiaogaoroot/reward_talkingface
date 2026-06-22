import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class EvalPair:
    sample_index: int
    clip_id: str
    identity_key: str
    ref_image_path: Path
    audio_path: Path
    gt_video_path: Path
    baseline_video_path: Path
    guided_video_path: Path
    reward_log_path: Path

    @property
    def sample_name(self) -> str:
        return f"{self.sample_index:04d}_{self.clip_id}"

    @property
    def complete(self) -> bool:
        return (
            self.ref_image_path.exists()
            and self.gt_video_path.exists()
            and self.baseline_video_path.exists()
            and self.guided_video_path.exists()
        )


def read_jsonl(path: str | Path) -> List[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_hdtf_manifest(path: str | Path) -> Dict[str, dict]:
    return {str(row["clip_id"]): row for row in read_jsonl(path)}


def load_eval_pairs(
    *,
    generation_root: str | Path,
    manifest_path: str | Path,
    selected_clips_path: Optional[str | Path] = None,
    baseline_label: str = "scale0",
    guided_label: str = "scale0p01",
) -> List[EvalPair]:
    generation_root = Path(generation_root).resolve()
    manifest = read_hdtf_manifest(manifest_path)
    selected_path = (
        Path(selected_clips_path)
        if selected_clips_path is not None
        else generation_root / "selected_clips.jsonl"
    )
    pairs = []
    for row in read_jsonl(selected_path):
        clip_id = str(row["clip_id"])
        if clip_id not in manifest:
            raise KeyError(f"{clip_id} missing from manifest {manifest_path}")
        manifest_row = manifest[clip_id]
        sample_index = int(row["sample_index"])
        sample_name = f"{sample_index:04d}_{clip_id}"
        pairs.append(
            EvalPair(
                sample_index=sample_index,
                clip_id=clip_id,
                identity_key=str(row.get("identity_key") or manifest_row.get("identity_key", "")),
                ref_image_path=Path(row.get("ref_image_path") or manifest_row["ref_image"]).resolve(),
                audio_path=Path(row.get("audio_path") or manifest_row["audio_path"]).resolve(),
                gt_video_path=Path(manifest_row["video_path"]).resolve(),
                baseline_video_path=generation_root / baseline_label / sample_name / "merge_video.mp4",
                guided_video_path=generation_root / guided_label / sample_name / "merge_video.mp4",
                reward_log_path=generation_root / guided_label / sample_name / "reward_guidance_log.jsonl",
            )
        )
    return pairs


def pair_scan_summary(pairs: Iterable[EvalPair]) -> dict:
    total = 0
    complete = 0
    missing = {"ref": 0, "gt": 0, "baseline": 0, "guided": 0}
    for pair in pairs:
        total += 1
        if pair.complete:
            complete += 1
        if not pair.ref_image_path.exists():
            missing["ref"] += 1
        if not pair.gt_video_path.exists():
            missing["gt"] += 1
        if not pair.baseline_video_path.exists():
            missing["baseline"] += 1
        if not pair.guided_video_path.exists():
            missing["guided"] += 1
    return {"total": total, "complete_pairs": complete, "missing": missing}
