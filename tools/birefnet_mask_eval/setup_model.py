#!/usr/bin/env python3
"""Download muscgab/manga-text-mask-birefnet (and optional baseline ONNX models) into weights/."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

BIREFNET_REPO_ID = "muscgab/manga-text-mask-birefnet"
DETECTOR_REPO_ID = "ogkalu/comic-text-and-bubble-detector"
PADDLE_REPO_ID = "Kellenok/PP-OCRv6_manga"
AOT_REPO_ID = "ogkalu/aot-inpainting"
HAYAI_REPO_ID = "JustANormalTinkerer/hayai-inpaint-nano"
DISTILL_REPO_ID = "cinderella233/comic-text-mask-distill"

DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

BIREFNET_CORE_FILES = (
    "config.json",
    "modeling.py",
    "predict.py",
    "requirements.txt",
)

BIREFNET_VARIANT_FILES = {
    "coverage": "manga-text-mask-birefnet-coverage.safetensors",
    "glyph": "manga-text-mask-birefnet-glyph.safetensors",
}


PADDLE_REVISION = "d090c421598eadd2e179ad62c29ff0767492072c"
DETECTOR_REVISION = "16e8a622f91fabc6b5b65c96d32d1183f8843546"
DISTILL_REVISION = "1cc58e9e156690e0cb917731ecbca868789693b0"


def build_download_plan(
    variants: str,
    with_detector: bool = False,
    with_paddle_det: bool = False,
    with_aot: bool = False,
    with_hayai: bool = False,
    with_distill: bool = False,
) -> list[tuple[str, str, str, str]]:
    """Return list of (repo_id, revision, remote_filename, local_filename)."""
    plan: list[tuple[str, str, str, str]] = []
    if variants != "none":
        plan.extend((BIREFNET_REPO_ID, "main", name, name) for name in BIREFNET_CORE_FILES)
    if variants in ("coverage", "both"):
        name = BIREFNET_VARIANT_FILES["coverage"]
        plan.append((BIREFNET_REPO_ID, "main", name, name))
    if variants in ("glyph", "both"):
        name = BIREFNET_VARIANT_FILES["glyph"]
        plan.append((BIREFNET_REPO_ID, "main", name, name))
    if with_detector:
        plan.append((DETECTOR_REPO_ID, DETECTOR_REVISION, "detector-v4-s_int8.onnx", "detector-v4-s_int8.onnx"))
    if with_paddle_det:
        plan.append((PADDLE_REPO_ID, PADDLE_REVISION, "det/manga_det_v0.2_fp16.onnx", "manga_det_v0.2_fp16.onnx"))
    if with_aot:
        plan.append((AOT_REPO_ID, "main", "aot.onnx", "aot.onnx"))
    if with_hayai:
        plan.append((HAYAI_REPO_ID, "main", "hayai_inpaint_nano_512.onnx", "hayai/hayai_inpaint_nano_512.onnx"))
        plan.append((HAYAI_REPO_ID, "main", "config.json", "hayai/config.json"))
    if with_distill:
        plan.append((DISTILL_REPO_ID, DISTILL_REVISION, "comic-text-mask-distill-int8.onnx", "distill/comic-text-mask-distill-int8.onnx"))
        plan.append((DISTILL_REPO_ID, DISTILL_REVISION, "config.json", "distill/config.json"))
        plan.append((DISTILL_REPO_ID, DISTILL_REVISION, "LICENSE", "distill/LICENSE"))
        plan.append((DISTILL_REPO_ID, DISTILL_REVISION, "THIRD_PARTY_NOTICES.md", "distill/THIRD_PARTY_NOTICES.md"))
    return plan


def _download_hf_hub(
    repo_id: str, revision: str, remote_name: str, target_path: Path, force: bool
) -> None:
    from huggingface_hub import hf_hub_download

    target_path.parent.mkdir(parents=True, exist_ok=True)
    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename=remote_name,
            local_dir=str(target_path.parent) if "/" not in remote_name else None,
            force_download=force,
        )
    )
    if cached.resolve() != target_path.resolve():
        shutil.copyfile(cached, target_path)


def _download_urllib(
    repo_id: str, revision: str, remote_name: str, target_path: Path
) -> None:
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{remote_name}"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=180) as response, tmp_path.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp_path.replace(target_path)


def download_plan(
    weights_dir: Path,
    plan: list[tuple[str, str, str, str]],
    force: bool = False,
) -> list[Path]:
    weights_dir.mkdir(parents=True, exist_ok=True)
    try:
        import huggingface_hub  # noqa: F401
        use_hf = True
    except ImportError:
        use_hf = False

    ready: list[Path] = []
    for repo_id, revision, remote_name, local_name in plan:
        target = weights_dir / local_name
        if target.exists() and target.stat().st_size > 0 and not force:
            print(f"[skip] {local_name} already present at {target}")
            ready.append(target)
            continue

        print(f"[download] {repo_id}@{revision[:10]}/{remote_name} -> {target}")
        if use_hf:
            _download_hf_hub(repo_id, revision, remote_name, target, force=force)
        else:
            _download_urllib(repo_id, revision, remote_name, target)
        ready.append(target)
    return ready


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help=f"Target directory for downloaded model files (default: {DEFAULT_WEIGHTS_DIR})",
    )
    parser.add_argument(
        "--variant",
        choices=("coverage", "glyph", "both", "none"),
        default="both",
        help="Which BiRefNet weight variant(s) to download (default: both)",
    )
    parser.add_argument(
        "--with-detector",
        action="store_true",
        help="Also download detector-v4-s_int8.onnx from ogkalu/comic-text-and-bubble-detector",
    )
    parser.add_argument(
        "--with-paddle-det",
        action="store_true",
        help="Also download manga_det_v0.2_fp16.onnx from Kellenok/PP-OCRv6_manga for baseline masks",
    )
    parser.add_argument(
        "--with-aot",
        action="store_true",
        help="Also download aot.onnx from ogkalu/aot-inpainting for optional inpaint previews",
    )
    parser.add_argument(
        "--with-hayai",
        action="store_true",
        help="Also download hayai_inpaint_nano_512.onnx and config.json from JustANormalTinkerer/hayai-inpaint-nano",
    )
    parser.add_argument(
        "--with-distill",
        action="store_true",
        help="Also download comic-text-mask-distill-int8.onnx and metadata from cinderella233/comic-text-mask-distill",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download BiRefNet weights plus detector, Paddle det, AOT, Hayai Nano, and Distill ONNX models",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_download_plan(
        variants=args.variant,
        with_detector=args.with_detector or args.all,
        with_paddle_det=args.with_paddle_det or args.all,
        with_aot=args.with_aot or args.all,
        with_hayai=args.with_hayai or args.all,
        with_distill=args.with_distill or args.all,
    )
    try:
        ready = download_plan(args.weights_dir.resolve(), plan, force=args.force)
    except Exception as exc:
        print(f"[error] download failed: {exc}", file=sys.stderr)
        return 1
    print(f"[ok] {len(ready)} file(s) ready in {args.weights_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
