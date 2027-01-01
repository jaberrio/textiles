#!/usr/bin/env python3
"""One-command weight downloader and channels-last preparer for wenis/pixal3d.

Usage:
    cp -r programs/wenis/pixal3d "$HOME/models/pixal3d-pkg"
    HF_TOKEN=<your_hf_token> python3 "$HOME/models/pixal3d-pkg/prepare_weights.py" \
        --pkg-dir "$HOME/models/pixal3d-pkg"

Zero-copy policy:
- All 4 x 1.3B Pixal3D BF16 Flow DiTs (Comfy-Org/Pixal3D MIT repack), both 948 MB F16
  SC-VAE decoders, and DINOv3-ViT-L/16 (1.21 GB F32) are placed directly in <pkg-dir>/weights/
  and loaded zero-copy by Loom.
- Only 5 small helper parameter files are generated in <pkg-dir>/parameter/:
  1. t3d_meta.safetensors (~1 KB): SLAT normalization mean/std
  2. ss_dec_cl.safetensors (~148 MB): SS 3D Conv decoder transposed to [27, Co, Ci] F16
  3. birefnet_cl.safetensors (~890 MB): MIT BiRefNet BN-folded F32 [K, Co, Ci]
  4. moge_v1_cl.safetensors (~1.26 GB): MIT MoGe v1 model.pt -> F32 safetensors [K, Co, Ci]
  5. naf_cl.safetensors (~2.7 MB): Apache-2.0 NAF naf_release.pth -> F32 safetensors [K, Co, Ci]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_torch():
    try:
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError as exc:
        sys.exit(
            f"Missing dependency ({exc}). Install PyTorch (CPU is sufficient) and safetensors:\n"
            "  pip install torch safetensors"
        )
    return torch, safe_open, save_file

PINNED_HF_FILES = [
    # Pixal3D BF16 single-view DiTs (MIT)
    ("Comfy-Org/Pixal3D", "18e1dedea2294d98e81a74897e6e760fb268ac07",
     "diffusion_models/pixal3d_bf16.safetensors", "pixal3d/pixal3d_bf16.safetensors"),
    # Shared TRELLIS.2 SC-VAE decoders + normalization metadata (MIT)
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "pipeline.json", "trellis2/pipeline.json"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors", "trellis2/ckpts/shape_dec_next_dc_f16c32_fp16.safetensors"),
    ("microsoft/TRELLIS.2-4B", "af44b45f2e35a493886929c6d786e563ec68364d",
     "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors", "trellis2/ckpts/tex_dec_next_dc_f16c32_fp16.safetensors"),
    # Shared TRELLIS SS Decoder (MIT)
    ("microsoft/TRELLIS-image-large", "25e0d31ffbebe4b5a97464dd851910efc3002d96",
     "ckpts/ss_dec_conv3d_16l8_fp16.safetensors", "trellis2/ckpts/ss_dec_conv3d_16l8_fp16.safetensors"),
    # ZhengPeng7 BiRefNet (MIT — replaces non-commercial briaai/RMBG-2.0)
    ("ZhengPeng7/BiRefNet", "ee8863f3d5a45cee9a24359528309b5b8b8ced06",
     "model.safetensors", "birefnet/model.safetensors"),
    # MoGe v1 (MIT — replaces non-commercial Ruicheng/moge-vitl-v2 / moge-2-vitl)
    ("Ruicheng/moge-vitl", "ad326bfb61facd6c52b5a825bc1e34d7c97d9672",
     "model.pt", "moge/model.pt"),
]

NAF_URL = "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth"
NAF_SHA256 = "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _header_int(headers, name: str) -> int | None:
    raw = headers.get(name) if headers is not None else None
    if raw is None:
        return None
    try:
        val = int(str(raw).strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def _header_sha256(headers) -> str | None:
    if headers is None:
        return None
    raw = headers.get("X-Linked-ETag")
    if not raw:
        return None
    cleaned = str(raw).strip()
    if cleaned.startswith("W/"):
        cleaned = cleaned[2:].strip()
    cleaned = cleaned.strip('"').lower()
    if _SHA256_RE.match(cleaned):
        return cleaned
    return None


class _LinkedHeaderRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self) -> None:
        super().__init__()
        self.linked_size: int | None = None
        self.linked_sha256: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if self.linked_size is None:
            self.linked_size = _header_int(headers, "X-Linked-Size")
        if self.linked_sha256 is None:
            self.linked_sha256 = _header_sha256(headers)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _verify_safetensors_size(path: Path, size: int) -> None:
    if size < 8:
        raise SystemExit(f"Truncated safetensors file {path} ({size} bytes)")
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if 8 + hdr_len > size:
            raise SystemExit(
                f"Truncated safetensors header in {path}: need {8 + hdr_len} bytes, got {size}"
            )
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    max_end = 0
    for key, meta in header.items():
        if key == "__metadata__" or not isinstance(meta, dict):
            continue
        offsets = meta.get("data_offsets")
        if isinstance(offsets, list) and len(offsets) == 2:
            max_end = max(max_end, int(offsets[1]))
    expected_total = 8 + hdr_len + max_end
    if size < expected_total:
        raise SystemExit(
            f"Truncated safetensors payload in {path}: expected at least {expected_total} bytes, got {size}"
        )


def _safetensors_problem(path: Path) -> str | None:
    """Says why a file is not a complete safetensors file, or returns None."""
    try:
        _verify_safetensors_size(path, path.stat().st_size)
    except (SystemExit, ValueError, AttributeError) as exc:
        return str(exc) or f"Invalid safetensors file {path}"
    return None


def _source_record(dst: Path) -> Path:
    return dst.with_name(dst.name + ".source.json")


def _recorded_source(dst: Path) -> Dict[str, str] | None:
    try:
        return json.loads(_source_record(dst).read_text())
    except (OSError, ValueError):
        return None


def _can_reuse(dst: Path, source: Dict[str, str] | None) -> bool:
    """Reuses a cached file only if it is complete and, when `source` is given, came from it."""
    if not dst.exists() or dst.stat().st_size == 0:
        return False
    problem = _safetensors_problem(dst) if dst.suffix == ".safetensors" else None
    if problem:
        print(f"  [refresh] {problem}")
        return False
    if source is not None:
        recorded = _recorded_source(dst)
        if recorded != source:
            print(f"  [refresh] {dst}: cached from {recorded or 'an unrecorded source'}, want {source}")
            return False
    return True


def check_offline_source(dst: Path, source: Dict[str, str]) -> None:
    recorded = _recorded_source(dst)
    if recorded is None:
        print(f"  [offline] {dst} has no source record; cannot confirm it is {source}")
    elif recorded != source:
        raise SystemExit(f"{dst} came from {recorded}, not {source}. Run again without --offline.")


def download_url(url: str, dst: Path, token: str | None = None,
                 expected_sha256: str | None = None, label: str = "",
                 source: Dict[str, str] | None = None) -> None:
    if _can_reuse(dst, source):
        if expected_sha256:
            got = sha256_file(dst)
            if got != expected_sha256:
                raise SystemExit(
                    f"SHA-256 mismatch on cached {dst}: got {got}, expected {expected_sha256}. "
                    "Remove the file and re-run."
                )
        print(f"  [cached] {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [download] {label or url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "halogen-loom-prepare/1.0"})
    if token and "huggingface.co" in url:
        req.add_header("Authorization", f"Bearer {token}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        written = 0
        hasher = hashlib.sha256()
        redir = _LinkedHeaderRedirectHandler()
        opener = urllib.request.build_opener(redir)
        with opener.open(req, timeout=120) as resp, open(tmp, "wb") as out:
            expected_len = _header_int(resp.headers, "Content-Length")
            if expected_len is None:
                expected_len = _header_int(resp.headers, "X-Linked-Size")
            if expected_len is None:
                expected_len = redir.linked_size
            header_sha = _header_sha256(resp.headers) or redir.linked_sha256
            want_sha = expected_sha256.lower() if expected_sha256 else header_sha
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if want_sha:
                    hasher.update(chunk)
        if written == 0:
            raise SystemExit(f"Empty download from {label or url}")
        if expected_len is not None and written != expected_len:
            raise SystemExit(
                f"Incomplete download for {label or url}: received {written} of {expected_len} bytes"
            )
        if want_sha and hasher.hexdigest().lower() != want_sha:
            raise SystemExit(
                f"SHA-256 mismatch downloading {url}: got {hasher.hexdigest().lower()}, expected {want_sha}"
            )
        if dst.suffix == ".safetensors":
            _verify_safetensors_size(tmp, written)
        _source_record(dst).unlink(missing_ok=True)
        tmp.replace(dst)
        if source is not None:
            _source_record(dst).write_text(json.dumps(source, indent=2) + "\n")
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        if exc.code in (401, 403):
            raise SystemExit(
                f"HTTP {exc.code} downloading {label or url}.\n"
                "If this is a gated repository (such as facebook/dinov3-vitl16-pretrain-lvd1689m),\n"
                "accept its license on Hugging Face and export HF_TOKEN=<your_token>\n"
                "(or pass --dinov3-repo <mirror> --dinov3-rev <commit>)."
            ) from None
        raise SystemExit(f"HTTP {exc.code} downloading {url}: {exc.reason}") from None
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_file_atomic(tensors: Dict[str, "torch.Tensor"], dst: Path) -> None:
    _, _, save_file = _require_torch()
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        save_file(tensors, str(tmp))
        tmp.replace(dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_st(path: Path) -> Dict[str, "torch.Tensor"]:
    _, safe_open, _ = _require_torch()
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def prepare_meta(wroot: Path, out_dir: Path, force: bool) -> None:
    torch, _, _ = _require_torch()
    dst = out_dir / "t3d_meta.safetensors"
    if not force and dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    pjson = json.loads((wroot / "trellis2/pipeline.json").read_text())["args"]
    tensors = {
        "shape_mean": torch.tensor(pjson["shape_slat_normalization"]["mean"], dtype=torch.float32),
        "shape_std": torch.tensor(pjson["shape_slat_normalization"]["std"], dtype=torch.float32),
        "tex_mean": torch.tensor(pjson["tex_slat_normalization"]["mean"], dtype=torch.float32),
        "tex_std": torch.tensor(pjson["tex_slat_normalization"]["std"], dtype=torch.float32),
    }
    save_file_atomic(tensors, dst)
    print(f"  wrote {dst} ({dst.stat().st_size} B)")


def prepare_ss_dec(wroot: Path, out_dir: Path, force: bool) -> None:
    dst = out_dir / "ss_dec_cl.safetensors"
    if not force and dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    sd = load_st(wroot / "trellis2/ckpts/ss_dec_conv3d_16l8_fp16.safetensors")
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if v.ndim == 5:
            co, ci, d, h, w = v.shape
            out[k] = v.permute(2, 3, 4, 0, 1).reshape(d * h * w, co, ci).contiguous()
        else:
            out[k] = v.contiguous()
    save_file_atomic(out, dst)
    print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def prepare_birefnet(wroot: Path, out_dir: Path, force: bool) -> None:
    torch, _, _ = _require_torch()
    dst = out_dir / "birefnet_cl.safetensors"
    if not force and dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    sd = load_st(wroot / "birefnet/model.safetensors")
    out: Dict[str, torch.Tensor] = {}
    bn_prefixes = sorted(set(k.rsplit(".", 1)[0] for k in sd if k.endswith(".running_mean")))
    bn_skip = set()
    for p in bn_prefixes:
        w = sd[f"{p}.weight"].float()
        b = sd[f"{p}.bias"].float()
        rm = sd[f"{p}.running_mean"].float()
        rv = sd[f"{p}.running_var"].float()
        scale = w * torch.rsqrt(rv + 1e-5)
        shift = b - rm * scale
        out[f"{p}.scale"] = scale.contiguous()
        out[f"{p}.shift"] = shift.contiguous()
        for sfx in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
            bn_skip.add(f"{p}.{sfx}")
    for k, v in sd.items():
        if k in bn_skip or k.endswith(".num_batches_tracked"):
            continue
        vf = v.float() if v.is_floating_point() else v
        if vf.ndim == 4:
            co, ci, kh, kw = vf.shape
            out[k] = vf.permute(2, 3, 0, 1).reshape(kh * kw, co, ci).contiguous()
        else:
            out[k] = vf.contiguous()
    save_file_atomic(out, dst)
    print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def prepare_moge(wroot: Path, out_dir: Path, force: bool) -> None:
    torch, _, _ = _require_torch()
    dst = out_dir / "moge_v1_cl.safetensors"
    if not force and dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    ckpt = torch.load(str(wroot / "moge/model.pt"), map_location="cpu", weights_only=True)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        vf = v.float() if v.is_floating_point() else v
        if vf.ndim == 4:
            co, ci, kh, kw = vf.shape
            out[k] = vf.permute(2, 3, 0, 1).reshape(kh * kw, co, ci).contiguous()
        else:
            out[k] = vf.contiguous()
    save_file_atomic(out, dst)
    print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def prepare_naf(wroot: Path, out_dir: Path, force: bool) -> None:
    torch, _, _ = _require_torch()
    dst = out_dir / "naf_cl.safetensors"
    if not force and dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst}")
        return
    ckpt = torch.load(str(wroot / "naf/naf_release.pth"), map_location="cpu", weights_only=True)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        vf = v.float() if v.is_floating_point() else v
        if vf.ndim == 4:
            co, ci, kh, kw = vf.shape
            out[k] = vf.permute(2, 3, 0, 1).reshape(kh * kw, co, ci).contiguous()
        else:
            out[k] = vf.contiguous()
    save_file_atomic(out, dst)
    print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def verify_package_files(pkg_dir: Path) -> None:
    card_path = pkg_dir / "model.json"
    if not card_path.is_file():
        return
    card = json.loads(card_path.read_text())
    missing = []
    broken = []
    for variant in card.get("variants", {}).values():
        for svc in variant.get("services", {}).values():
            for grp in svc.get("parameters", {}).values():
                for item in grp.get("files", []):
                    p = pkg_dir / item["path"]
                    if not p.is_file() or p.stat().st_size == 0:
                        missing.append(item["path"])
                    elif p.suffix == ".safetensors":
                        problem = _safetensors_problem(p)
                        if problem:
                            broken.append(problem)
    if missing:
        raise SystemExit(
            "Package is incomplete; missing required weight files:\n  " + "\n  ".join(missing)
        )
    if broken:
        raise SystemExit("Package has damaged weight files:\n  " + "\n  ".join(broken))


def main() -> int:
    ap = argparse.ArgumentParser(description="Download and prepare weights for wenis/pixal3d")
    ap.add_argument("--pkg-dir", type=Path, default=Path(__file__).resolve().parent,
                    help="Target package directory containing model.json")
    ap.add_argument("--dinov3-repo", default="facebook/dinov3-vitl16-pretrain-lvd1689m",
                    help="Hugging Face repo for DINOv3-ViT-L/16 (gated; requires HF_TOKEN)")
    ap.add_argument("--dinov3-rev", default="ea8dc2863c51be0a264bab82070e3e8836b02d51")
    ap.add_argument("--offline", action="store_true", help="Skip downloads; convert existing weights/ only")
    ap.add_argument("--force", action="store_true", help="Rebuild derived parameter/*.safetensors even if present")
    args = ap.parse_args()
    _require_torch()

    wroot = args.pkg_dir / "weights"
    proot = args.pkg_dir / "parameter"
    proot.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    dino_source = {"repository": args.dinov3_repo, "revision": args.dinov3_rev,
                   "file": "model.safetensors"}

    if not args.offline:
        print(f"Downloading pinned upstream weights into {wroot} ...")
        for repo, rev, remote, rel in PINNED_HF_FILES:
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{remote}"
            download_url(url, wroot / rel, token, label=f"{repo}@{rev[:10]}:{remote}")
        download_url(NAF_URL, wroot / "naf/naf_release.pth",
                     expected_sha256=NAF_SHA256, label="valeoai/NAF:naf_release.pth")
        dino_url = f"https://huggingface.co/{args.dinov3_repo}/resolve/{args.dinov3_rev}/model.safetensors"
        download_url(dino_url, wroot / "dinov3/model.safetensors", token,
                     label=f"{args.dinov3_repo}@{args.dinov3_rev[:10]}:model.safetensors",
                     source=dino_source)
    else:
        check_offline_source(wroot / "dinov3/model.safetensors", dino_source)

    print(f"Preparing channels-last helper parameters in {proot} ...")
    prepare_meta(wroot, proot, args.force)
    prepare_ss_dec(wroot, proot, args.force)
    prepare_birefnet(wroot, proot, args.force)
    prepare_moge(wroot, proot, args.force)
    prepare_naf(wroot, proot, args.force)
    verify_package_files(args.pkg_dir)
    print(f"Ready: {args.pkg_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
