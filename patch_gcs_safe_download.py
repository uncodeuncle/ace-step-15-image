#!/usr/bin/env python3
"""Patch acestep/api/model_download.py for Cloud Run GCS FUSE safety.

HuggingFace snapshot_download uses POSIX file locks (.lock) and symlinks that stall
on Cloud Storage FUSE (gcsfuse). This patch stages downloads one subfolder at a time
in native ephemeral /tmp/hf_stage (peak <= 4.5 GB), copies cleanly via shutil.copyfile
into /app/checkpoints (the mounted regional GCS bucket), writes a .gcs_done marker,
and deletes /tmp/hf_stage immediately.
"""

from pathlib import Path

TARGET = Path("/app/acestep/api/model_download.py")

PATCHED_CONTENT = '''"""Model auto-download helpers (Cloud Run GCS FUSE safe staging)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

MODEL_REPO_MAPPING = {
    "acestep-v15-turbo": "ACE-Step/Ace-Step1.5",
    "acestep-5Hz-lm-1.7B": "ACE-Step/Ace-Step1.5",
    "vae": "ACE-Step/Ace-Step1.5",
    "Qwen3-Embedding-0.6B": "ACE-Step/Ace-Step1.5",
    "acestep-5Hz-lm-0.6B": "ACE-Step/acestep-5Hz-lm-0.6B",
    "acestep-5Hz-lm-4B": "ACE-Step/acestep-5Hz-lm-4B",
    "acestep-v15-base": "ACE-Step/acestep-v15-base",
    "acestep-v15-sft": "ACE-Step/acestep-v15-sft",
    "acestep-v15-turbo-shift3": "ACE-Step/acestep-v15-turbo-shift3",
}

DEFAULT_REPO_ID = "ACE-Step/Ace-Step1.5"
UNIFIED_SUBFOLDERS = ("vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B", "acestep-v15-turbo")


def _copy_tree_no_meta(src_dir: Path, dst_dir: Path) -> int:
    """Copy regular files with plain shutil.copyfile (100% safe on gcsfuse, no chmod/utime/lock)."""
    copied = 0
    for root, _dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        # Skip huggingface internal .cache metadata
        if rel_root.parts and rel_root.parts[0] == ".cache":
            continue
        out_root = dst_dir / rel_root
        out_root.mkdir(parents=True, exist_ok=True)
        for fn in files:
            if fn.endswith(".lock"):
                continue
            sp = Path(root) / fn
            dp = out_root / fn
            if sp.is_symlink():
                sp = sp.resolve()
            if not sp.is_file():
                continue
            if dp.is_file() and dp.stat().st_size == sp.stat().st_size:
                continue
            shutil.copyfile(sp, dp)
            copied += 1
    return copied


def _subfolder_ready(checkpoint_dir: Path, sub: str) -> bool:
    d = checkpoint_dir / sub
    if not d.is_dir():
        return False
    if (d / ".gcs_done").is_file():
        return True
    # Also accept pre-populated directories that already contain model weights
    for p in d.iterdir():
        if p.is_file() and p.suffix in (".safetensors", ".bin", ".pt") and p.stat().st_size > 1_000_000:
            return True
    return False


def _stage_and_copy_to_gcs(repo_id: str, local_dir: str, model_name: str) -> str:
    from huggingface_hub import snapshot_download

    ckpt = Path(local_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    stage_base = Path("/tmp/hf_stage")

    is_unified = repo_id in (DEFAULT_REPO_ID, "ACE-Step/Ace-Step1.5")
    if is_unified:
        targets = list(UNIFIED_SUBFOLDERS)
        if model_name not in targets:
            targets.append(model_name)
        for sub in targets:
            if _subfolder_ready(ckpt, sub):
                print(f"[Model Download] {sub} already present in {ckpt}", flush=True)
                continue
            stage_dir = stage_base / sub
            shutil.rmtree(stage_dir, ignore_errors=True)
            stage_dir.mkdir(parents=True, exist_ok=True)
            patterns = [f"{sub}/**"]
            if not (ckpt / "config.json").is_file():
                patterns.append("config.json")
            print(f"[Model Download] Staging {repo_id}:{sub} into {stage_dir} ...", flush=True)
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(stage_dir),
                allow_patterns=patterns,
                max_workers=4,
            )
            n = _copy_tree_no_meta(stage_dir, ckpt)
            (ckpt / sub).mkdir(parents=True, exist_ok=True)
            (ckpt / sub / ".gcs_done").write_text("ok\\n", encoding="utf-8")
            shutil.rmtree(stage_dir, ignore_errors=True)
            print(f"[Model Download] Synced {sub} -> {ckpt / sub} ({n} files)", flush=True)
        shutil.rmtree(stage_base, ignore_errors=True)
        return str(ckpt / model_name)

    if _subfolder_ready(ckpt, model_name):
        return str(ckpt / model_name)
    stage_dir = stage_base / model_name
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Model Download] Staging {repo_id} into {stage_dir} ...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(stage_dir),
        max_workers=4,
    )
    dst = ckpt / model_name
    n = _copy_tree_no_meta(stage_dir, dst)
    (dst / ".gcs_done").write_text("ok\\n", encoding="utf-8")
    shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.rmtree(stage_base, ignore_errors=True)
    print(f"[Model Download] Synced {model_name} -> {dst} ({n} files)", flush=True)
    return str(dst)


def can_access_google(timeout: float = 3.0) -> bool:
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(("www.google.com", 443))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def download_from_huggingface(repo_id: str, local_dir: str, model_name: str) -> str:
    return _stage_and_copy_to_gcs(repo_id, local_dir, model_name)


def download_from_modelscope(repo_id: str, local_dir: str, model_name: str) -> str:
    return _stage_and_copy_to_gcs(repo_id, local_dir, model_name)


def ensure_model_downloaded(model_name: str, checkpoint_dir: str) -> str:
    ckpt = Path(checkpoint_dir)
    if _subfolder_ready(ckpt, model_name):
        print(f"[Model Download] Model {model_name} already exists at {ckpt / model_name}", flush=True)
        return str(ckpt / model_name)
    repo_id = MODEL_REPO_MAPPING.get(model_name, DEFAULT_REPO_ID)
    return _stage_and_copy_to_gcs(repo_id, checkpoint_dir, model_name)
'''

assert TARGET.is_file(), f"Missing {TARGET}"
TARGET.write_text(PATCHED_CONTENT, encoding="utf-8")
print("Patched", TARGET, "successfully")
