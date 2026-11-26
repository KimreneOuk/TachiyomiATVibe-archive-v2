"""FrozenRunStore: the write-once bundle with hash-verified provenance.

Layout (contract v3):
  <root>/manifest.json
  <root>/pages/<page_id>/{scan,raw_flux,draft,refine_input,shipped[,palette_card]}.png
  <root>/pages/<page_id>/refs/ref_<n>.<ext>
  <root>/masks/<page_id>/*.png
  <root>/variants/<page_id>/V{n}.png
  <root>/renders/<page_id>/*.png
  <root>/metrics.json
  <root>/report.md

bw_orig: the scan is stored byte-exactly as received from pages.json
(no decode/re-encode) and its sha256 is pinned in the manifest — the
original B&W page is the provenance root every variant is measured
against.

Captured files are written once and never modified; derived files are
re-derivable and re-verified against the manifest on every load. Every
captured file records {sha256, bytes, stage_id, source_run_id, seed,
captured_utc} chaining each byte back to the capture side's per-run
artifact manifest (pipeline.artifacts.RunArtifacts / result.artifacts).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from pipeline.artifacts import (STAGE_FINAL, STAGE_FLUX_RAW, STAGE_MCV2_PREPARED,
                                STAGE_MCV2_RAW)

SCHEMA = "phase1-bench/3"

CAPTURED_FILES = ("scan", "raw_flux", "draft", "refine_input", "shipped",
                  "palette_card")
REQUIRED_CAPTURED = ("scan", "raw_flux", "shipped")

# Canonical capture-side stage id -> bundle filename (contract v3 mapping,
# keyed on pipeline.artifacts constants so the schema has one definition).
STAGE_MAP = {
    STAGE_FLUX_RAW: "raw_flux",
    STAGE_MCV2_RAW: "draft",
    STAGE_MCV2_PREPARED: "refine_input",
    STAGE_FINAL: "shipped",
    "palette": "palette_card",
}


class FrozenStoreError(RuntimeError):
    """Hash mismatch, immutability violation, or invalid input."""


def _utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclasses.dataclass(frozen=True)
class Crop:
    label: str
    x: int
    y: int
    w: int
    h: int


@dataclasses.dataclass(frozen=True)
class PageSpec:
    page_id: str
    scan_path: Path
    crops: tuple[Crop, ...]
    ref_paths: tuple[Path, ...] = ()
    seed: int | None = None
    config: dict[str, Any] = dataclasses.field(default_factory=dict, hash=False)


def _parse_ref_paths(obj: dict, label: str, *,
                     inherited: tuple[Path, ...] = ()) -> tuple[Path, ...]:
    has_single = "ref_path" in obj
    has_multi = "ref_paths" in obj
    if not has_single and not has_multi:
        return inherited
    single = obj.get("ref_path")
    multi = obj.get("ref_paths")
    if single is not None and multi is not None:
        raise FrozenStoreError(
            f"{label}: specify either 'ref_path' or 'ref_paths', not both")
    if has_single and not has_multi:
        if single is None:
            return ()
        if not isinstance(single, str) or not single.strip():
            raise FrozenStoreError(
                f"{label}: ref_path must be a non-empty string or null")
        p = Path(single)
        if not p.is_file():
            raise FrozenStoreError(f"{label}: ref not found: {p}")
        return (p,)
    if multi is None:
        return ()
    if not isinstance(multi, list):
        raise FrozenStoreError(f"{label}: ref_paths must be a list or null")
    out: list[Path] = []
    for item in multi:
        if not isinstance(item, str) or not item.strip():
            raise FrozenStoreError(
                f"{label}: ref_paths entries must be non-empty strings")
        p = Path(item)
        if not p.is_file():
            raise FrozenStoreError(f"{label}: ref not found: {p}")
        out.append(p)
    return tuple(out)


def _parse_seed(obj: dict, label: str, *,
                inherited: int | None = None) -> int | None:
    if "seed" not in obj:
        return inherited
    val = obj.get("seed")
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise FrozenStoreError(
            f"{label}: seed must be a non-negative integer or null (got {val!r})")
    return int(val)


def _parse_config(obj: dict, label: str) -> dict[str, Any]:
    if "config" not in obj:
        return {}
    raw_cfg = obj["config"]
    if not isinstance(raw_cfg, dict):
        raise FrozenStoreError(f"{label}: config must be a JSON object")
    if "seed" in raw_cfg:
        raise FrozenStoreError(
            f"{label}: specify 'seed' as a top-level/page field or --seed, not inside config")
    if raw_cfg.get("chapter_id"):
        raise FrozenStoreError(
            f"{label}: Phase 1 capture refuses chapter_id ref chaining "
            "(use explicit ref_path/ref_paths so consumed reference bytes are captured and hashed)")
    if raw_cfg.get("chain_reset"):
        raise FrozenStoreError(
            f"{label}: Phase 1 capture refuses chain_reset (chapter ref chaining disabled)")
    if raw_cfg.get("panel_mode"):
        raise FrozenStoreError(
            f"{label}: Phase 1 capture requires panel_mode=False")
    if "capture_raw" in raw_cfg and raw_cfg["capture_raw"] is not True:
        raise FrozenStoreError(
            f"{label}: Phase 1 capture requires capture_raw=True")
    return dict(raw_cfg)


def load_pages_json(path: Path) -> list[PageSpec]:
    """Parse + validate the coordinator-supplied bounded input list.

    Schema:
      {
        "seed": <optional int>,
        "config": <optional capture config dict>,
        "ref_path" | "ref_paths": <optional default ref(s)>,
        "pages": [{
          "page_id": str,
          "scan_path": str,
          "crops": [{"label","x","y","w","h"}],
          "ref_path" | "ref_paths": <optional per-page ref(s); null/[] = no-ref>,
          "seed": <optional per-page int>,
          "config": <optional per-page config overrides>
        }]
      }
    Model-specific config keys, enum values, and reference-count caps are
    validated against the live engine classes before GPU capture.
    Anything unlisted or malformed is an error — the harness never scans
    folders or picks images itself."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenStoreError(f"failed to load pages.json ({path}): {exc}") from exc
    if not isinstance(raw, dict):
        raise FrozenStoreError("pages.json root must be a JSON object")
    pages = raw.get("pages")
    if not isinstance(pages, list) or not pages:
        raise FrozenStoreError("pages.json must contain a non-empty 'pages' list")
    top_refs = _parse_ref_paths(raw, "pages.json")
    top_seed = _parse_seed(raw, "pages.json")
    top_cfg = _parse_config(raw, "pages.json")
    seen: set[str] = set()
    specs: list[PageSpec] = []
    for idx, entry in enumerate(pages):
        if not isinstance(entry, dict):
            raise FrozenStoreError(
                f"pages[{idx}] must be a JSON object (got {type(entry).__name__})")
        pid = entry.get("page_id")
        scan_path = entry.get("scan_path")
        if not pid or not isinstance(pid, str):
            raise FrozenStoreError(f"page entry missing page_id: {entry!r}")
        if pid in seen:
            raise FrozenStoreError(f"duplicate page_id: {pid}")
        seen.add(pid)
        if not scan_path or not isinstance(scan_path, str):
            raise FrozenStoreError(f"page {pid}: missing scan_path")
        scan_path = Path(scan_path)
        if not scan_path.is_file():
            raise FrozenStoreError(f"page {pid}: scan not found: {scan_path}")
        raw_crops = entry.get("crops")
        if raw_crops is None:
            raw_crops = []
        elif not isinstance(raw_crops, list):
            raise FrozenStoreError(f"page {pid}: crops must be a list")
        crops = []
        for c in raw_crops:
            if not isinstance(c, dict):
                raise FrozenStoreError(f"page {pid}: bad crop {c!r}")
            try:
                if any(isinstance(c[k], bool) for k in ("x", "y", "w", "h")):
                    raise TypeError("crop coordinate cannot be boolean")
                if not isinstance(c["label"], str):
                    raise TypeError("crop label must be a string")
                crop = Crop(label=c["label"], x=int(c["x"]), y=int(c["y"]),
                            w=int(c["w"]), h=int(c["h"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise FrozenStoreError(f"page {pid}: bad crop {c!r}: {exc}") from exc
            if not crop.label:
                raise FrozenStoreError(f"page {pid}: crop label required")
            if crop.w <= 0 or crop.h <= 0:
                raise FrozenStoreError(f"page {pid}: crop {crop.label} has non-positive size")
            if crop.x < 0 or crop.y < 0:
                raise FrozenStoreError(f"page {pid}: crop {crop.label} has negative origin")
            crops.append(crop)
        ref_paths = _parse_ref_paths(entry, f"page {pid}", inherited=top_refs)
        seed = _parse_seed(entry, f"page {pid}", inherited=top_seed)
        page_cfg = {**top_cfg, **_parse_config(entry, f"page {pid}")}
        specs.append(PageSpec(
            page_id=pid,
            scan_path=scan_path,
            crops=tuple(crops),
            ref_paths=ref_paths,
            seed=seed,
            config=page_cfg,
        ))
    return specs


class FrozenStore:
    def __init__(self, root: Path, manifest: dict):
        self.root = Path(root)
        self.manifest = manifest

    # ---- creation / loading ---------------------------------------------

    @classmethod
    def create(cls, root: Path, bench_id: str, host_info: dict,
               provenance: dict) -> "FrozenStore":
        root = Path(root)
        if root.exists() and any(root.iterdir()):
            raise FrozenStoreError(f"bundle root not empty: {root}")
        root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": SCHEMA,
            "bench_id": bench_id,
            "created_utc": _utcnow(),
            "host": dict(host_info),
            "provenance": dict(provenance),
            "pages": {},
        }
        store = cls(root, manifest)
        store._write_manifest()
        return store

    @classmethod
    def load(cls, root: Path) -> "FrozenStore":
        root = Path(root)
        mpath = root / "manifest.json"
        if not mpath.is_file():
            raise FrozenStoreError(f"no manifest at {mpath}")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if manifest.get("schema") != SCHEMA:
            raise FrozenStoreError(
                f"schema mismatch: bundle {manifest.get('schema')!r}, harness {SCHEMA!r}")
        store = cls(root, manifest)
        store._verify()
        return store

    # ---- capture side ---------------------------------------------------

    def capture_page(
        self,
        page_id: str,
        files: dict[str, bytes],
        provenance: dict,
        *,
        references: list[tuple[str, bytes, str | None]] | None = None,
    ) -> None:
        """Persist one page's captured bytes, write-once.

        files: subset of {scan, raw_flux, draft, refine_input, shipped, palette_card}
        (scan + raw_flux + shipped required — scan IS bw_orig, preserved
        byte-exactly). provenance: {stage_id, source_run_id, seed} shared
        by the files, optional per-file overrides under "files".
        references: optional sequence of (filename, raw_bytes, source_path)
        stored verbatim under pages/<page_id>/refs/<filename> and verified
        on every load.
        Refuses if the page or any file already exists."""
        if page_id in self.manifest["pages"]:
            raise FrozenStoreError(f"page already captured: {page_id}")
        for key in REQUIRED_CAPTURED:
            if key not in files:
                raise FrozenStoreError(f"page {page_id}: missing required capture '{key}'")
        unknown = set(files) - set(CAPTURED_FILES)
        if unknown:
            raise FrozenStoreError(f"page {page_id}: unknown capture keys: {sorted(unknown)}")
        pdir = self.root / "pages" / page_id
        pdir.mkdir(parents=True, exist_ok=True)
        entry: dict = {
            "seed": provenance.get("seed"),
            "params": provenance.get("params", {}),
            "references": [],
            "references_status": provenance.get("references_status"),
            "refs_fingerprint": provenance.get("refs_fingerprint"),
            "palette": provenance.get("palette"),
            "palette_refs_count": provenance.get("palette_refs_count"),
            "hints_fingerprint": provenance.get("hints_fingerprint"),
            "workflow_sha256s": provenance.get("workflow_sha256s"),
            "warm_evidence": provenance.get("warm_evidence", {}),
            "warm_label": provenance.get("warm_label", "unknown"),
            "timings": provenance.get("timings", {}),
            "vram": provenance.get("vram", {}),
            "artifacts_unavailable": provenance.get("artifacts_unavailable", {}),
            "artifacts_wall_secs": provenance.get("artifacts_wall_secs", {}),
            "captured": {},
        }
        for key, data in files.items():
            target = pdir / f"{key}.png"
            if target.exists():
                raise FrozenStoreError(f"capture immutability: {target} exists")
            prov = dict(provenance.get("files", {}).get(key, {}))
            prov.setdefault("stage_id", {"raw_flux": STAGE_FLUX_RAW,
                                         "draft": STAGE_MCV2_RAW,
                                         "refine_input": STAGE_MCV2_PREPARED,
                                         "shipped": STAGE_FINAL,
                                         "palette_card": "palette",
                                         "scan": "input_page"}.get(key, key))
            prov.setdefault("source_run_id", provenance.get("source_run_id"))
            prov.setdefault("seed", provenance.get("seed"))
            prov["captured_utc"] = _utcnow()
            target.write_bytes(data)  # verbatim: bw_orig and stage bytes, no re-encode
            entry["captured"][key] = {
                "sha256": _sha(data), "bytes": len(data),
                "stage_id": prov["stage_id"],
                "source_run_id": prov.get("source_run_id"),
                "seed": prov.get("seed"),
                "captured_utc": prov["captured_utc"],
            }
        if references:
            rdir = pdir / "refs"
            rdir.mkdir(parents=True, exist_ok=True)
            for idx, (fname, rdata, src_path) in enumerate(references):
                clean = Path(fname).name
                if not clean or clean in (".", ".."):
                    raise FrozenStoreError(f"page {page_id}: bad reference filename {fname!r}")
                target = rdir / clean
                if target.exists():
                    raise FrozenStoreError(f"capture immutability: {target} exists")
                target.write_bytes(rdata)  # verbatim reference bytes
                entry["references"].append({
                    "index": idx,
                    "relpath": self._rel(target),
                    "source_path": src_path,
                    "sha256": _sha(rdata),
                    "bytes": len(rdata),
                    "captured_utc": _utcnow(),
                })
        self.manifest["pages"][page_id] = entry
        self._write_manifest()

    def record_scan_hash(self, page_id: str, scan_sha: str) -> None:
        """Record the scan's (bw_orig) ingested sha256 from pages.json."""
        self.manifest["pages"][page_id]["scan_ingested_sha256"] = scan_sha
        self._write_manifest()

    def sync(self) -> None:
        self._write_manifest()

    # ---- derive side ----------------------------------------------------

    def add_derived(self, page_id: str, category: str, name: str,
                    data: bytes, deriv_id: str | None = None) -> Path:
        """Write a derived file (variants | masks | renders).

        With ``deriv_id``, the file is scoped under
        ``derivations/<deriv_id>/`` — different restoration versions never
        collide or overwrite each other; re-deriving the SAME version must
        be byte-identical (a content mismatch is a determinism failure).
        Without it (legacy root scope), same-name same-content is
        idempotent and same-name different-content is an error (stale
        bundle)."""
        if page_id not in self.manifest["pages"]:
            raise FrozenStoreError(f"unknown page: {page_id}")
        base = self.root / "derivations" / deriv_id if deriv_id else self.root
        ddir = base / category / page_id
        ddir.mkdir(parents=True, exist_ok=True)
        target = ddir / name
        sha = _sha(data)
        if target.exists():
            existing = _sha(target.read_bytes())
            if existing != sha:
                if deriv_id:
                    raise FrozenStoreError(
                        f"nondeterministic derive: {target} already exists "
                        "with different content for the same derivation")
                raise FrozenStoreError(
                    f"derived conflict: {target} exists with different content")
            return self._rel(target)
        target.write_bytes(data)
        if deriv_id is None:
            bucket = self.manifest["pages"][page_id].setdefault("derived", {})
        else:
            bucket = (self.manifest["pages"][page_id]
                      .setdefault("derivations", {}).setdefault(deriv_id, {}))
        bucket.setdefault(category, {})[name] = {"sha256": sha, "bytes": len(data)}
        self._write_manifest()
        return self._rel(target)

    def record_derivation(self, deriv_id: str, restoration_sources: dict,
                          pages: list[str]) -> bool:
        """Register a derivation version in the manifest. Returns True when
        this id is new (first derivation seen for these restoration
        sources). Timestamps live here — never inside metrics.json, which
        must stay byte-deterministic."""
        derivs = self.manifest.setdefault("derivations", {})
        is_new = deriv_id not in derivs
        entry = derivs.setdefault(deriv_id, {
            "restoration_sources": dict(restoration_sources),
            "created_utc": _utcnow(),
        })
        entry["last_derived_utc"] = _utcnow()
        entry["pages"] = sorted(pages)
        self.manifest["latest_derivation"] = deriv_id
        self._write_manifest()
        return is_new

    def write_derivation_metrics(self, deriv_id: str, metrics: dict) -> Path:
        """Per-version metrics snapshot: derivations/<id>/metrics.json.

        A second derive under the same derivation id must reproduce the
        exact same bytes; any difference is a determinism defect, not a
        silent overwrite (results from different restoration versions live
        side by side, never on top of each other)."""
        data = json.dumps(metrics, indent=2, sort_keys=True).encode("utf-8")
        ddir = self.root / "derivations" / deriv_id
        ddir.mkdir(parents=True, exist_ok=True)
        target = ddir / "metrics.json"
        if target.is_file() and target.read_bytes() != data:
            raise FrozenStoreError(
                f"nondeterministic derive: metrics for derivation {deriv_id} "
                "changed while its restoration sources did not")
        target.write_bytes(data)
        deriv = self.manifest.setdefault("derivations", {}).setdefault(deriv_id, {})
        deriv["metrics_sha256"] = _sha(data)
        self._write_manifest()
        return target

    def write_metrics(self, metrics: dict) -> Path:
        data = json.dumps(metrics, indent=2, sort_keys=True).encode("utf-8")
        target = self.root / "metrics.json"
        target.write_bytes(data)
        self.manifest["metrics_sha256"] = _sha(data)
        self._write_manifest()
        return target

    def write_report(self, text: str) -> Path:
        target = self.root / "report.md"
        data = text.encode("utf-8")
        target.write_bytes(data)
        self.manifest["report_sha256"] = _sha(data)
        self._write_manifest()
        return target

    # ---- internals -------------------------------------------------------

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def _write_manifest(self) -> None:
        data = json.dumps(self.manifest, indent=2, sort_keys=True).encode("utf-8")
        tmp = self.root / "manifest.json.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, self.root / "manifest.json")

    def _verify(self) -> None:
        problems = []
        for pid, entry in self.manifest["pages"].items():
            for key, rec in entry.get("captured", {}).items():
                f = self.root / "pages" / pid / f"{key}.png"
                problems += self._check(f, rec, f"captured {pid}/{key}")
            for rec in entry.get("references", []) or []:
                rel = rec.get("relpath")
                f = self.root / rel if rel else self.root / "__missing_ref__"
                problems += self._check(f, rec, f"reference {pid}/{rec.get('index', '?')}")
            for category, files in entry.get("derived", {}).items():
                for name, rec in files.items():
                    f = self.root / category / pid / name
                    problems += self._check(f, rec, f"derived {pid}/{category}/{name}")
            for deriv_id, cats in entry.get("derivations", {}).items():
                for category, files in cats.items():
                    for name, rec in files.items():
                        f = (self.root / "derivations" / deriv_id /
                             category / pid / name)
                        problems += self._check(
                            f, rec, f"derived {deriv_id}/{pid}/{category}/{name}")
        for name in ("metrics", "report"):
            sha = self.manifest.get(f"{name}_sha256")
            f = self.root / f"{name}.json" if name == "metrics" else self.root / "report.md"
            if sha and f.is_file():
                problems += self._check(f, {"sha256": sha}, f"top-level {name}")
        for deriv_id, deriv in self.manifest.get("derivations", {}).items():
            sha = deriv.get("metrics_sha256")
            if sha:
                f = self.root / "derivations" / deriv_id / "metrics.json"
                problems += self._check(f, {"sha256": sha},
                                        f"derivation {deriv_id} metrics")
        if problems:
            raise FrozenStoreError("bundle tamper check failed:\n  " + "\n  ".join(problems))

    @staticmethod
    def _check(path: Path, rec: dict, label: str) -> list[str]:
        if not path.is_file():
            return [f"{label}: missing file {path}"]
        actual = _sha(path.read_bytes())
        if actual != rec.get("sha256"):
            return [f"{label}: sha256 mismatch ({path})"]
        return []

    def read_page_png(self, page_id: str, key: str) -> bytes:
        return (self.root / "pages" / page_id / f"{key}.png").read_bytes()
