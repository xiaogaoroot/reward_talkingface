#!/usr/bin/env python3
import argparse
import shutil
import sys
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = REPO_ROOT / "hallo2_lrm_reward" / "eval_models"

SYNCNET_REPO = "lithiumice/syncnet"
FVD_REPO = "flateon/FVD-I3D-torchscript"
SYNCNET_MODEL_URL = "https://raw.githubusercontent.com/joonson/syncnet_python/master/SyncNetModel.py"


def _copy_hf_file(repo_id: str, filename: str, dst: Path, *, dry_run: bool, force: bool) -> None:
    if dst.exists() and not force:
        print(f"exists: {dst}")
        return
    print(f"download hf://{repo_id}/{filename} -> {dst}")
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    shutil.copy2(src, dst)


def _download_url(url: str, dst: Path, *, dry_run: bool, force: bool) -> None:
    if dst.exists() and not force:
        print(f"exists: {dst}")
        return
    print(f"download {url} -> {dst}")
    if dry_run:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    dst.write_bytes(response.content)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    parser.add_argument("--models", default="syncnet,fvd")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    model_root = Path(args.model_root).resolve()
    requested = {item.strip().lower() for item in args.models.replace(",", " ").split() if item.strip()}
    if not requested:
        raise ValueError("--models must contain at least one model group")
    unknown = requested - {"syncnet", "fvd"}
    if unknown:
        raise ValueError(f"Unknown model group(s): {sorted(unknown)}")

    print(f"model_root: {model_root}")
    if "syncnet" in requested:
        syncnet_dir = model_root / "syncnet"
        _copy_hf_file(SYNCNET_REPO, "syncnet_v2.model", syncnet_dir / "syncnet_v2.model", dry_run=args.dry_run, force=args.force)
        _copy_hf_file(SYNCNET_REPO, "sfd_face.pth", syncnet_dir / "sfd_face.pth", dry_run=args.dry_run, force=args.force)
        _download_url(SYNCNET_MODEL_URL, syncnet_dir / "SyncNetModel.py", dry_run=args.dry_run, force=args.force)

    if "fvd" in requested:
        _copy_hf_file(
            FVD_REPO,
            "i3d_torchscript.pt",
            model_root / "fvd" / "i3d_torchscript.pt",
            dry_run=args.dry_run,
            force=args.force,
        )

    print("done")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
