"""Phase 1 benchmark CLI — the sandbox entrypoint.

Run from colorization_server:  python -m sandbox.benchmark --help

Subcommands:
  init    --bundle DIR [--bench-id ID]
      Creates a fresh bundle: host info + repo source hashes recorded as
      creation provenance (review Finding 1).
  derive  --bundle DIR --pages PAGES_JSON
      Freeze-checks the bundle, computes masks + V0..V6 + metrics + renders
      from the captured raws (CPU only, deterministic). Outputs are
      derivation-versioned: the derivation id is the hash of the
      restoration-affecting sources, so newer restoration code derives NEW
      versioned results against the SAME frozen raws (no recapture);
      previous derivation snapshots are never overwritten, and a version
      change is announced loudly. Source drift vs bundle creation is
      recorded explicitly, never refused. raw/draft/prepared images are
      aligned to the scan's dimensions when they differ, and the
      interpolation used is recorded per page.
  report  --bundle DIR
      Builds report.md from metrics.json + manifest.
  capture --bundle DIR --pages PAGES_JSON [--seed N] --allow-gpu-capture
           [--draft-source SRC] [--draft-style STYLE] [--gpu-index N]
           [--comfy-address HOST:PORT] [--server-address HOST:PORT]
      The supervised GPU session (see sandbox.capture; refuses without the
      flag and fails closed when busy/unobservable; panel_mode off; explicit
      seed/config; optional vetted refs per PageSpec; stage files redirected
      under the bundle; auto-initializes a fresh bundle path first).

No subcommand writes anywhere but the bundle directory. Nothing imports
torch at module level; capture touches the engine stack lazily.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from sandbox import capture
from sandbox import metrics as mets
from sandbox import render_crops
from sandbox.capture import (CaptureRefused, assert_capture_allowed,
                             run_capture, validate_capture_request)
from sandbox.frozen_store import FrozenStore, FrozenStoreError, load_pages_json
from sandbox.repo_bridge import (REPO_DIR, derivation_code_sources,
                                 derivation_inputs, derivation_sources,
                                 sha256_bytes, source_provenance)
from sandbox.restoration_variants import (VARIANT_IDS, VARIANTS, mask_bundle,
                                          run_variant)

HARNESS_VERSION = "sandbox-bench/3"


def _decode_png(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FrozenStoreError("undecodable png in bundle")
    return bgr


def _bool_png(mask: np.ndarray) -> bytes:
    return render_crops.encode_png(mask.astype(np.uint8) * 255)


def host_info() -> dict:
    info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "platform": platform.platform(),
        "harness_version": HARNESS_VERSION,
        "gpu_name": None,   # never claimed; the sampler reports separately
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu_name"] = (torch.cuda.get_device_name(0)
                            if torch.cuda.is_available() else None)
    except Exception:
        pass
    return info


def run_init(bundle: Path, bench_id: str | None) -> Path:
    """Create a fresh bundle with full creation provenance."""
    bid = bench_id or f"bench-{time.strftime('%Y%m%d-%H%M%S')}"
    FrozenStore.create(bundle, bid, host_info(),
                       {"repo_dir": str(REPO_DIR),
                        "repo_sources": source_provenance()})
    return Path(bundle) / "manifest.json"


def _derivation_id(inputs: dict) -> str:
    """Identity of one derivation version: the hash over EVERYTHING that
    can change derived outputs — shipped restoration semantics AND the
    sandbox implementation that computes metrics/renders — plus the
    harness version. Capture-side files (the frozen generation provenance)
    are deliberately NOT part of it: iterating restoration or sandbox code
    on the same frozen raws must not require a recapture, while any such
    change mints a new, separately-archived version."""
    payload = json.dumps({"harness": HARNESS_VERSION, "sources": inputs},
                         sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _check_scan_ingested(store: FrozenStore, page_id: str, scan_bytes: bytes) -> None:
    """bw_orig check: the bundle's scan must stay byte-identical to the
    pages.json source it was ingested from."""
    entry = store.manifest["pages"][page_id]
    sha = sha256_bytes(scan_bytes)
    recorded = entry.get("scan_ingested_sha256")
    if recorded is None:
        store.record_scan_hash(page_id, sha)
    elif recorded != sha:
        raise FrozenStoreError(
            f"page {page_id}: bw_orig (scan) bytes no longer match the "
            "ingested sha256")


def _align(data: bytes, key: str, scan_shape: tuple, pid: str,
           alignments: dict) -> np.ndarray:
    """Decode a captured stage image and align it to the scan's dimensions
    when they differ (drafts and raws may come from native inference
    resolutions). The interpolation used is recorded per page so the
    alignment is explicit, never implicit (review Finding 4)."""
    img = _decode_png(data)
    h, w = scan_shape[:2]
    if img.shape[:2] == (h, w):
        return img
    downscale = img.shape[0] * img.shape[1] > h * w
    aligned = cv2.resize(img, (w, h),
                         interpolation=cv2.INTER_AREA if downscale
                         else cv2.INTER_LANCZOS4)
    alignments[key] = "area-downscale" if downscale else "lanczos4-upscale"
    return aligned


def _derive_pages(store: FrozenStore, specs, timings: dict, bundle: Path,
                  deriv_id: str) -> dict[str, dict]:
    derived_metrics: dict[str, dict] = {}
    for spec in specs:
        pid = spec.page_id
        if pid not in store.manifest["pages"]:
            raise FrozenStoreError(
                f"page {pid} is not captured in this bundle — run capture first")
        scan_bytes = store.read_page_png(pid, "scan")
        _check_scan_ingested(store, pid, scan_bytes)
        scan = _decode_png(scan_bytes)
        raw_bytes = store.read_page_png(pid, "raw_flux")
        raw_orig = _decode_png(raw_bytes)     # shipped chain consumes this verbatim
        alignments: dict = {}
        raw = _align(raw_bytes, "raw_flux", scan.shape, pid, alignments)
        pdir = bundle / "pages" / pid

        def optional(key: str) -> np.ndarray | None:
            path = pdir / f"{key}.png"
            return (_align(path.read_bytes(), key, scan.shape, pid, alignments)
                    if path.is_file() else None)

        draft = optional("draft")
        prepared = optional("refine_input")
        if alignments:
            store.manifest["pages"][pid]["alignment"] = alignments

        masks = mask_bundle(scan)
        for mname, mask in masks.items():
            store.add_derived(pid, "masks", f"{mname}.png", _bool_png(mask),
                              deriv_id=deriv_id)

        variant_imgs: dict[str, np.ndarray] = {}
        page_metrics: dict = {}
        for vid in VARIANT_IDS:
            t0 = time.perf_counter()
            out = run_variant(vid, raw_orig, scan)
            timings[f"{pid}.{vid}"] = round(time.perf_counter() - t0, 4)
            store.add_derived(pid, "variants", f"{vid}.png",
                              render_crops.encode_png(out), deriv_id=deriv_id)
            variant_imgs[vid] = out
            refs = {"raw": raw, "draft": draft, "prepared": prepared}
            entry = mets.evaluate_variant(vid, out, scan, refs, masks)
            entry["factor"] = VARIANTS[vid].factor
            entry["name"] = VARIANTS[vid].name
            entry["input_bytes_sha256"] = {
                "scan": sha256_bytes(scan_bytes),
                "raw_flux": sha256_bytes(raw_bytes)}
            for key in ("draft", "refine_input"):
                path = pdir / f"{key}.png"
                if path.is_file():
                    entry["input_bytes_sha256"][key] = sha256_bytes(path.read_bytes())
            page_metrics[vid] = entry

        strip = render_crops.render_full_strip(scan, variant_imgs)
        store.add_derived(pid, "renders", "strip_full.png", render_crops.encode_png(strip),
                          deriv_id=deriv_id)
        for crop in spec.crops:
            cstrip = render_crops.render_crop_strip(scan, variant_imgs, crop)
            store.add_derived(pid, "renders", f"crop_{crop.label}.png",
                              render_crops.encode_png(cstrip), deriv_id=deriv_id)
        store.manifest["pages"][pid]["derived_order"] = list(VARIANT_IDS)
        derived_metrics[pid] = page_metrics
        store.sync()
    return derived_metrics


def run_derive(bundle: Path, pages_json: Path) -> Path:
    store = FrozenStore.load(bundle)          # tamper check first
    # Source drift vs bundle creation is RECORDED, never refused (see
    # _derivation_id): newer restoration code derives new versioned results
    # against the same frozen raws — capture once, iterate cheaply.
    derive_sources = source_provenance()
    restoration = derivation_sources()
    implementation = derivation_code_sources()
    deriv_id = _derivation_id(derivation_inputs())
    specs = load_pages_json(pages_json)

    # Validate page existence and subset integrity upfront BEFORE mutating
    # manifest or derived files.
    for spec in specs:
        if spec.page_id not in store.manifest["pages"]:
            raise FrozenStoreError(
                f"page {spec.page_id} is not captured in this bundle — run capture first")
    requested_pages = sorted(spec.page_id for spec in specs)
    existing_deriv = store.manifest.get("derivations", {}).get(deriv_id)
    if existing_deriv is not None:
        recorded_pages = sorted(existing_deriv.get("pages", []))
        if recorded_pages != requested_pages:
            raise FrozenStoreError(
                f"derivation {deriv_id} already recorded for pages {recorded_pages}; "
                f"refusing derive with different page subset {requested_pages}")

    prev_latest = store.manifest.get("latest_derivation")
    created = store.manifest.get("provenance", {}).get("repo_sources", {})
    drift = {rel: {"created_with": created[rel], "derived_with": sha}
             for rel, sha in derive_sources.items() if created.get(rel) != sha}
    env = store.manifest.setdefault("derive_env", {})
    if drift:
        env["source_drift"] = drift
    else:
        env.pop("source_drift", None)  # stale note from an earlier derive
    timings: dict = {}
    # Derive must be byte-reproducible. Two OpenCV internals break that:
    # transparent OpenCL acceleration (run-to-run float variance on GPU
    # paths) and multithreaded reductions (float summation order). OpenCL
    # is switched off for the process — there is no readable previous state
    # to restore (cv2.ocl exposes only setUseOpenCL) — and thread count is
    # restored after the derive window.
    prev_threads = cv2.getNumThreads()
    if hasattr(cv2, "ocl"):
        cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    try:
        derived_metrics = _derive_pages(store, specs, timings, bundle, deriv_id)
    finally:
        cv2.setNumThreads(prev_threads)
    store.manifest["metrics"] = derived_metrics
    env.update({"opencv_threads": 1, "opencl": "off",
                "reason": "byte-reproducible derive"})
    store.record_derivation(deriv_id, restoration,
                            [spec.page_id for spec in specs])
    deriv_entry = store.manifest["derivations"][deriv_id]
    if prev_latest and prev_latest != deriv_id:
        # operational lineage lives in the manifest — metrics.json stays
        # byte-deterministic for a given restoration version
        deriv_entry["previous_derivation"] = prev_latest
    # Capture-vs-derive hashes and their differences are per-derivation
    # RECORDS (manifest + report), not metrics content: they can evolve
    # between derives of the same restoration version (capture-side edits,
    # provenance corrections) without breaking the same-id determinism
    # guarantee.
    deriv_entry["sources"] = {
        "restoration": restoration,
        "implementation": implementation,
        "all_repo_sources": derive_sources,
        "bundle_creation": created,
        "drift_vs_creation": drift,
    }

    # metrics.json (the per-derivation snapshot AND the root latest copy)
    # is deterministic and self-describing: it names the restoration
    # version and the implementation version that produced it — the union
    # of both hash sets is exactly the derivation id's payload, so any
    # consumer can re-derive the id from the artifact and verify it.
    # Reproducible by checking out those sources; results from different
    # versions live side by side, never on top of each other. No
    # timestamps, no bundle-state: sorted keys, floats quantized to 6
    # decimals as a guard for the one cv2-based metric (quality_score's
    # sub-scores).
    metrics_doc = {
        "schema": "phase1-metrics/2",
        "harness_version": HARNESS_VERSION,
        "bench_id": store.manifest["bench_id"],
        "derivation": {
            "id": deriv_id,
            "restoration_sources": restoration,
            "implementation_sources": implementation,
        },
        "variants": {vid: {"name": VARIANTS[vid].name,
                           "factor": VARIANTS[vid].factor,
                           "shipped_value": VARIANTS[vid].shipped,
                           "value": VARIANTS[vid].value}
                     for vid in VARIANT_IDS},
        "pages": _quantize(derived_metrics),
    }
    store.write_derivation_metrics(deriv_id, metrics_doc)
    store.write_metrics(metrics_doc)   # root latest copy, self-labeled
    store.manifest["derive_timings_secs"] = timings
    store.sync()

    # The version change is loud, never silent (results from different
    # versions are archived side by side; raws untouched).
    if prev_latest is None:
        print(f"derivation {deriv_id}: recorded (first derivation for this bundle)")
    elif prev_latest == deriv_id:
        print(f"derivation {deriv_id}: unchanged")
    else:
        print(f"WARNING: derivation version changed since the previous "
              f"derivation ({prev_latest} -> {deriv_id}); restoration or "
              f"implementation code changed. The previous results remain "
              f"archived under derivations/{prev_latest}/; the frozen raws "
              "are untouched")
    return bundle / "metrics.json"


def _quantize(obj):
    """Round every float to 6 decimals, recursively — see run_derive."""
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _quantize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_quantize(v) for v in obj]
    return obj


def _fmt_share(m: dict | None) -> str:
    if m is None or m.get("share") is None:
        return "n/a"
    return f"{m['share']:.4f} (n={m['n_ref_colored']})"


def run_report(bundle: Path) -> Path:
    store = FrozenStore.load(bundle)
    metrics = json.loads((bundle / "metrics.json").read_text(encoding="utf-8"))
    deriv_id = store.manifest.get("latest_derivation")
    derivs = store.manifest.get("derivations", {})
    lines: list[str] = []
    lines.append("# Phase 1 benchmark report")
    lines.append("")
    lines.append(f"- bundle: `{store.manifest['bench_id']}` "
                 f"(schema {store.manifest['schema']})")
    lines.append(f"- harness: `{metrics['harness_version']}`")
    lines.append(f"- derivation: `{deriv_id}` (restoration version; "
                 f"{len(derivs)} recorded: "
                 f"{', '.join(sorted(d[:8] for d in derivs)) or 'none'})")
    deriv = derivs.get(deriv_id, {})
    if deriv.get("sources"):
        src = deriv["sources"]
        lines.append(f"- derivation sources: restoration {len(src['restoration'])} "
                     f"files, implementation {len(src.get('implementation', {}))} "
                     f"files, all repo {len(src['all_repo_sources'])} files, "
                     f"capture-time {len(src['bundle_creation'])} files; "
                     f"differences vs creation: "
                     f"`{json.dumps(src['drift_vs_creation'], sort_keys=True)}`")
    drift = store.manifest.get("derive_env", {}).get("source_drift")
    if drift:
        lines.append(f"- **source drift since bundle creation** (recorded, not "
                     f"refused — re-derived with newer code): "
                     f"`{json.dumps(drift, sort_keys=True)}`")
    n_capture_sources = len(store.manifest.get("provenance", {})
                            .get("repo_sources", {}))
    lines.append(f"- capture-time repo sources: {n_capture_sources} files, "
                 "sha256-recorded in manifest.provenance; the frozen raws "
                 "never change after capture")
    cap_sess = store.manifest.get("capture_session", {})
    if cap_sess.get("contention_check"):
        cc = cap_sess["contention_check"]
        lines.append(f"- contention check (non-atomic={not cc.get('atomic', False)}): "
                     f"`{json.dumps(cc, sort_keys=True)}`")
    if cap_sess.get("model_capabilities"):
        mc = cap_sess["model_capabilities"]
        lines.append(f"- model capabilities & bounds: "
                     f"`{json.dumps(mc, sort_keys=True)}`")
    first = next(iter(store.manifest["pages"].values()), {})
    if first.get("vram"):
        lines.append(f"- GPU peak sampling (per page, labeled): "
                     f"`{json.dumps(first['vram'], sort_keys=True)}`")
    lines.append("")
    lines.append("Each variant changes exactly one factor from V0, the shipped "
                 "`restore_native_ink` parity baseline; all derive from the same "
                 "frozen raw per page (bw_orig = the byte-exact scan). Hue "
                 "retention is measured against the colored references (flux_raw "
                 "and mcv2_prepared); halo metrics are signed deltas vs the raw "
                 "on the restore-boundary ring (positive = desaturation / "
                 "brightening halo, negative = gain).")
    lines.append("")
    for vid, meta in metrics["variants"].items():
        lines.append(f"- **{vid} {meta['name']}** — {meta['factor']}: "
                     f"{meta['shipped_value']} → {meta['value']}")
    lines.append("")

    for pid, page in metrics["pages"].items():
        lines.append(f"## {pid}")
        lines.append("")
        run = store.manifest["pages"][pid]
        lines.append(f"- warm label: **{run.get('warm_label', 'unknown')}** "
                     f"(evidence: `{json.dumps(run.get('warm_evidence', {}), sort_keys=True)}`)")
        lines.append(f"- capture provenance: seed=`{run.get('seed')!r}`, "
                     f"refs=`{len(run.get('references', []))}`, "
                     f"references_status=`{json.dumps(run.get('references_status'), sort_keys=True)}`, "
                     f"refs_fingerprint=`{run.get('refs_fingerprint')!r}`, "
                     f"hints_fingerprint=`{run.get('hints_fingerprint')!r}`, "
                     f"palette=`{json.dumps(run.get('palette'), sort_keys=True)}`, "
                     f"params=`{json.dumps(run.get('params', {}), sort_keys=True)}`")
        lines.append(f"- timings: `{json.dumps(run.get('timings', {}), sort_keys=True)}`")
        lines.append(f"- vram: `{json.dumps(run.get('vram', {}), sort_keys=True)}`")
        lines.append(f"- stage alignment: "
                     f"`{json.dumps(run.get('alignment', {}), sort_keys=True)}`")
        lines.append(f"- artifacts unavailable: "
                     f"`{json.dumps(run.get('artifacts_unavailable', {}), sort_keys=True)}`")
        lines.append("")
        strip = (bundle / "derivations" / deriv_id / "renders" / pid /
                 "strip_full.png")
        if strip.is_file():
            lines.append(f"![{pid} full page: scan | V0..V6]({strip.relative_to(bundle).as_posix()})")
            lines.append("")
        crops_dir = bundle / "derivations" / deriv_id / "renders" / pid
        crops = sorted(crops_dir.glob("crop_*.png")) if crops_dir.is_dir() else []
        for c in crops:
            lines.append(f"![{pid} {c.stem} at 300%]({c.relative_to(bundle).as_posix()})")
        lines.append("")
        vids = list(metrics["variants"])
        rows = [
            ("restore_fidelity", lambda m: f"{m['restore_fidelity']:.4f}"),
            ("hue_kept_raw", lambda m: _fmt_share(m["hue_kept_raw"])),
            ("hue_kept_prepared", lambda m: _fmt_share(m["hue_kept_prepared"])),
            ("chroma_mean", lambda m: f"{m['chroma_mean']:.2f}"),
            ("sat_delta_vs_scan", lambda m: f"{m['sat_delta_vs_scan']:+.2f}"),
            ("sat_delta_vs_raw", lambda m: f"{m.get('sat_delta_vs_raw', 0.0):+.2f}"),
            ("ring_chroma_drop", lambda m: f"{m['edge_halo']['ring_chroma_drop']:+.2f}"),
            ("ring_luma_shift", lambda m: f"{m['edge_halo']['ring_luma_shift']:+.2f}"),
            ("line_sharpness", lambda m: f"{m['line_sharpness']:.3f}"),
            ("ink_bleed", lambda m: f"{m['ink_bleed']:.2f}"),
            ("q_score", lambda m: str(m["q_score"]["score"])),
        ]
        lines.append("| metric | " + " | ".join(vids) + " |")
        lines.append("|---" * (len(vids) + 1) + "|")
        for name, fmt in rows:
            cells = [fmt(page[vid]) for vid in vids]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    return store.write_report(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sandbox.benchmark",
                                 description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bundle", required=True, type=Path)
        p.add_argument("--pages", type=Path)

    d = sub.add_parser("derive", help="compute variants + metrics + renders (CPU)")
    common(d)
    r = sub.add_parser("report", help="build report.md from metrics.json")
    common(r)
    i = sub.add_parser("init", help="create a fresh benchmark bundle")
    i.add_argument("--bundle", required=True, type=Path)
    i.add_argument("--bench-id", default=None)
    c = sub.add_parser("capture", help="supervised GPU capture session")
    common(c)
    c.add_argument("--seed", type=int, default=None,
                   help="explicit identical seed across pages (must match pages.json if both given)")
    c.add_argument("--seed-base", type=int, default=None,
                   help="sequential seed base (seed_base + i); conflicts with --seed or mismatched pages.json seed")
    c.add_argument("--engine", default=None, help="FLUX diffusion engine (validated against model)")
    c.add_argument("--encoder", default=None, help="FLUX text encoder (validated against model)")
    c.add_argument("--prompt", default=None, help="explicit FLUX prompt override")
    c.add_argument("--steps", type=int, default=None, help="FLUX steps (model-validated bounds)")
    c.add_argument("--megapixels", type=float, default=None, help="target megapixels (model-validated bounds)")
    c.add_argument("--cfg", type=float, default=None, help="CFG scale (model-validated bounds)")
    c.add_argument("--draft-refine", action=argparse.BooleanOptionalAction, default=None,
                   help="enable/disable MCV2 draft refine pass (capture default: enabled)")
    c.add_argument("--draft-source", default=None,
                   help="selectable draft source (validated against model)")
    c.add_argument("--draft-style", default=None,
                   help="ColorComic draft style preset (validated against model)")
    c.add_argument("--kv-cache", action=argparse.BooleanOptionalAction, default=None,
                   help="enable/disable KV cache in refine pass")
    c.add_argument("--pipeline", default=None, help="pipeline id (validated against registry)")
    c.add_argument("--allow-gpu-capture", action="store_true")
    c.add_argument("--comfy-address", default=None)
    c.add_argument("--server-address", default=None,
                   help="unified server HOST:PORT for contention check")
    c.add_argument("--allow-no-server", action="store_true",
                   help="proceed if unified server is unreachable (ComfyUI /queue still required)")
    c.add_argument("--gpu-index", type=int, default=None,
                   help="nvidia-smi device index to sample; default samples "
                        "every listed GPU and reports per-index")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "init":
            out = run_init(args.bundle, args.bench_id)
            print(f"bundle initialized: {out}")
        elif args.cmd == "derive":
            if args.pages is None:
                ap.error("derive requires --pages")
            out = run_derive(args.bundle, args.pages)
            print(f"metrics written: {out}")
        elif args.cmd == "report":
            out = run_report(args.bundle)
            print(f"report written: {out}")
        elif args.cmd == "capture":
            if args.pages is None:
                ap.error("capture requires --pages")
            assert_capture_allowed(args.allow_gpu_capture)
            specs = load_pages_json(args.pages)
            capture_config = {
                k: v for k, v in {
                    "engine": args.engine,
                    "encoder": args.encoder,
                    "prompt": args.prompt,
                    "steps": args.steps,
                    "megapixels": args.megapixels,
                    "cfg": args.cfg,
                    "draft_refine": args.draft_refine,
                    "draft_source": args.draft_source,
                    "draft_style": args.draft_style,
                    "kv_cache": args.kv_cache,
                    "pipeline": args.pipeline,
                }.items() if v is not None
            }
            manifest_exists = (args.bundle / "manifest.json").is_file()
            if not manifest_exists and args.bundle.exists() and any(args.bundle.iterdir()):
                raise FrozenStoreError(f"bundle root not empty: {args.bundle}")
            store = FrozenStore.load(args.bundle) if manifest_exists else None
            validate_capture_request(
                specs,
                seed=args.seed,
                seed_base=args.seed_base,
                capture_config=capture_config or None,
                existing_pages=store.manifest.get("pages", {}) if store is not None else None,
            )
            if store is None:
                # Avoid creating a fresh bundle if contention/observability fails.
                effective_comfy, effective_server = capture.resolve_capture_addresses(
                    comfy_address=args.comfy_address,
                    server_address=args.server_address,
                )
                capture.check_contention(
                    effective_comfy,
                    server_address=effective_server,
                    allow_no_server=args.allow_no_server,
                )
                out = run_init(args.bundle, None)
                print(f"initialized new bundle: {out}")
                store = FrozenStore.load(args.bundle)
            session = run_capture(
                store,
                specs,
                seed=args.seed,
                seed_base=args.seed_base,
                capture_config=capture_config or None,
                allow_gpu=args.allow_gpu_capture,
                comfy_address=args.comfy_address,
                server_address=args.server_address,
                allow_no_server=args.allow_no_server,
                gpu_index=args.gpu_index,
            )
            store.manifest["capture_session"] = session
            store.sync()
            print(f"captured {len(session['pages'])} pages; "
                  f"gpu: {json.dumps(session['gpu'])}")
    except (FrozenStoreError, CaptureRefused) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
