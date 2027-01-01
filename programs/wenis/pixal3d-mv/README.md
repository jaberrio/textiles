# `wenis/pixal3d-mv` — TencentARC Pixal3D Multi-View Native Loom Image-to-3D

Native AMD Loom (`kind: "mesh"` ABI v2) implementation of [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) Multi-View (`pipeline_mv.json`, TRELLIS.2 backbone) for **AMD Strix Halo (`gfx1151`, 124 GiB unified memory)** with zero-copy safetensors loading, MIT **BiRefNet** per-view alpha-only foreground matting (without cropping or rescaling), Apache-2.0 **NAF** guided feature upsampling, exact **`ProjGridMV`** streaming multi-view 2D→3D back-projection, deterministic Philox4x32-10 RNG, and native C++ watertight PBR `.glb` post-processing (zero Python at runtime; **no MoGe required**).

Review the [Meta DINOv3 License](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) before downloading the DINOv3 weights. All other model weights (`TencentARC/Pixal3D`, `microsoft/TRELLIS.2-4B`, `microsoft/TRELLIS-image-large`, `valeoai/NAF`, `ZhengPeng7/BiRefNet`) are MIT or Apache-2.0 licensed. Zero non-commercial helper weights (`briaai/RMBG-2.0`, `Ruicheng/moge-2-vitl`) are used.

## Architecture & Pipeline
1. **Stage 0A — Per-View Alpha-Only BiRefNet (MIT):** Views without an alpha channel run BiRefNet Swin-L matting **without cropping or rescaling**, preserving exact camera framing against `transform_matrix`. Views carrying alpha bypass BiRefNet automatically.
2. **Stage 0B — Streaming DINOv3-ViT-L/16 + NAF (Apache-2.0) + `ProjGridMV`:** Streams 1 view at a time into `F32` accumulators (`z_global_acc` `[5, 1024]` and `proj_acc` `[N, 1024/2048]`) using host-precomputed FP64 relative camera inverses $\mathrm{inv}(F \cdot C_0^{-1} \cdot C_i)$ and averages over $V \in \{1..8\}$ views (`multiview_fusion="average"`), keeping peak GPU memory constant from 1 to 8 views (`cos = 1.000000`, `rmse = 1e-6` vs PyTorch ROCm MV goldens across `z_global_mv`, `z_proj_ss_mv`, and `z_proj_shape512_mv`).
3. **Stage 1–4 — Pixal3D MV Flow DiTs + Shared SC-VAE Decoders:** 4 × 1.3B BF16 multi-view Flow DiTs (`ss`, `shape_512`, `shape_1024`, `tex_1024`, 30 blocks, 8-wave `gfx1151` WMMA GEMM + FlashAttention) feeding the shared F16 SS Decoder and 4-stage sparse SC-VAE Shape/Texture decoders (`512` and `1024` cascade).
4. **Stage 5 — Native C++ O-Voxel Extraction & PBR Bake:** Emits a compact, watertight, UV-mapped glTF 2.0 `.glb` (`~8 MiB`, ~50k faces, 0 open / 0 non-manifold edges, baked `baseColorTexture`, `metallicRoughnessTexture`, and tangent-space `normalTexture` PNGs) by default, or the untouched high-poly dual-grid `.glb` with `raw=true` / `target_faces=0`.

## Download the prepared package

A ready-to-run package with all weights already prepared is available on Hugging Face at [`peonist-ai/pixal3d-mv-loom`](https://huggingface.co/peonist-ai/pixal3d-mv-loom) (accept the Meta DINOv3 license on the model page, then download with no PyTorch or conversion step):

```bash
hf auth login
hf download peonist-ai/pixal3d-mv-loom --local-dir "$HOME/models/pixal3d-mv-pkg"
```

## Prepare weights (from upstream)

Weights are never committed to this repository. Copy the package folder outside the repo and run `prepare_weights.py` (downloads the 4 MIT `TencentARC/Pixal3D` MV checkpoints one shard at a time, converts them to BF16 `~11.0 GB` and deletes each temporary FP32 download immediately, downloads pinned MIT/Apache-2.0/DINOv3 shared models, verifies SHA-256 on `naf_release.pth`, and prepares the 4 compact `parameter/*.safetensors` helper files):

```bash
cp -r programs/wenis/pixal3d-mv "$HOME/models/pixal3d-mv-pkg"
HF_TOKEN=<your_hf_token> python3 "$HOME/models/pixal3d-mv-pkg/prepare_weights.py" \
  --pkg-dir "$HOME/models/pixal3d-mv-pkg"
```

*(Accept the gated Meta DINOv3 license on Hugging Face for `facebook/dinov3-vitl16-pretrain-lvd1689m`, or pass `--dinov3-repo <mirror> --dinov3-rev <commit>`.)*

The script records which DINOv3 repository and revision it downloaded. If you change either one, or if the cached file is incomplete or has no record, it downloads DINOv3 again (1.21 GB).

## Run on halogen

Mount the prepared package directory as `HALOGEN_CHECKPOINT` (pass `--ipc=host` or set `HALOGEN_MESH_TMP_DIR` for large 1024 `raw=true` meshes >64 MiB):

```bash
podman run --rm --ipc=host --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$HOME/models/pixal3d-mv-pkg:/models/package:ro" \
  -e HALOGEN_CHECKPOINT=/models/package \
  ghcr.io/peonist-ai/halogen-flash-server:latest
```

### 4-view eye-level orbit (`orbit4`, multipart upload)

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/3d/generations \
  -F "images=@view0_front.png" \
  -F "images=@view1_right.png" \
  -F "images=@view2_back.png" \
  -F "images=@view3_left.png" \
  -F "camera_rig=orbit4" \
  -F "resolution=512" -F "steps=12" -F "seed=42" \
  -o out.glb
```

### Explicit multi-view camera poses (`cameras[]`, JSON)

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/3d/generations \
  -H "Content-Type: application/json" \
  -d '{
    "images": ["<base64_view0>", "<base64_view1>", "<base64_view2>", "<base64_view3>"],
    "cameras": [
      {"transform_matrix": [[1,0,0,0],[0,0,-1,-3.119205],[0,1,0,0],[0,0,0,1]], "fov_deg": 20.0},
      {"transform_matrix": [[0,0,1,3.119205],[1,0,0,0],[0,1,0,0],[0,0,0,1]], "fov_deg": 20.0},
      {"transform_matrix": [[-1,0,0,0],[0,0,1,3.119205],[0,1,0,0],[0,0,0,1]], "fov_deg": 20.0},
      {"transform_matrix": [[0,0,-1,-3.119205],[-1,0,0,0],[0,1,0,0],[0,0,0,1]], "fov_deg": 20.0}
    ],
    "mesh_scale": 1.0,
    "resolution": 1024,
    "steps": 12,
    "seed": 42
  }' -o out_1024.glb
```

## Request parameters (`POST /v1/3d/generations`)

Accepts either `multipart/form-data` (`images` repeated 1–8 times, or single `image`) or `application/json` (`images[]` base64 array, or single `image`):

| Field | Default | Notes |
| :--- | :--- | :--- |
| `images` / `image` | *(required)* | 1–8 PNG/JPEG/WebP views (view 0 is the canonical front pose; RGBA alpha auto-skips BiRefNet per view) |
| `camera_rig` | *(optional)* | `"orbit4"`, `"orbit6"`, or `"orbit8"` — uniform eye-level Blender/NeRF Z-up azimuth poses (`fov_deg` default `20.0`, `distance = 0.55 / tan(fov/2)`); mutually exclusive with `cameras` |
| `cameras` | *(optional)* | Array of `V` pose objects: `{"transform_matrix": [[4x4 c2w]], "fov_deg": 20.0}` (optional `"camera_angle_x"` or `"mesh_scale"`) |
| `mesh_scale` | `1.0` | Positive finite object scale factor for `ProjGridMV` (`[0.01, 100]`) |
| `resolution` | `512` | `512` or `1024` (cascade) |
| `steps` | `12` | Flow-matching Euler steps (`1..50`) |
| `seed` | `0` | Deterministic 64-bit Philox4x32-10 RNG seed |
| `fov_deg` | `20.0` | Horizontal FOV in degrees `(0, 179)` used by `camera_rig` (or default for `cameras[]` entries omitting `fov_deg`) |
| `skip_birefnet` | auto per view | Explicit override (`true` = skip all views, `false` = force BiRefNet on all views) |
| `raw` | `false` | `false` = watertight UV-mapped PBR `.glb`; `true` = untouched high-poly O-Voxel `.glb` |
| `target_faces` | `50000` | QEM decimation target (`1000..500000`, or `0` for raw) |
| `texture_size` | `1024` | Square PBR atlas resolution (`512`, `1024`, `2048`, `4096`) |
| `remesh` | `true` | Narrow-band SDF watertight remesh before decimation |
| `response_format` | `"glb"` | `"glb"` (binary `model/gltf-binary`, sets `X-Loom-Mesh-Views`) or `"b64_json"` |

A mesh can hold at most 4,194,304 voxels at 512 and 16,777,216 at 1024. If an image needs more, or goes over a limit inside the decoder, the request fails instead of returning an incomplete mesh.

## Measured performance (AMD Strix Halo, `gfx1151`, ~115 W)

Measured on AMD Strix Halo (`gfx1151`, 124 GiB unified memory) on 4-view eye-level `orbit4` (`prop_helmet_mv4`, `512×512` RGBA, `fov=20°`, `steps=12`, `seed=42`) and 6-view elevated `cameras[]` (`prop_robot_mv6`, `fov=25°`):

| Workload | Res | Views | PyTorch ROCm BF16 (raw) | Loom Native (3-run warm med / live HTTP) | Speedup | Peak GPU Mem | Output Mesh (default PBR / raw) | Determinism |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `orbit4` RGBA (`prop_helmet_mv4`) | **512** | 4 | 108.20 s (1153 MHz, 40.6 W) | **47.56 s** raw / **51.18 s** HTTP PBR (`48.06 s` HTTP raw) | **2.28×** | **30.18 GiB** | `8.11 MiB`, 49.8k F, 0 open (`116.4 MiB` raw) | **3/3 Bit-Identical** |
| `orbit4` RGB w/ BiRefNet (`prop_helmet_mv4_rgb`) | **512** | 4 | — | **60.62 s** raw | — | 30.2 GiB | 1.59M V / 3.43M F raw | **Bit-Identical** |
| Elevated `cameras[]` (`prop_robot_mv6`) | **512** | 6 | — | **45.15 s** raw | — | 30.2 GiB | 1.25M V / 2.62M F raw | **Bit-Identical** |
| `orbit4` RGBA (`prop_helmet_mv4`) | **1024** | 4 | OOM on 46.8 GiB free RAM (SV ref: 766.51 s) | **290.04 s** raw / **297.30 s** PBR | **>2.64×** vs SV PT | ~31.5 GiB | `7.85 MiB`, 49.3k F, 0 open (`472.2 MiB` raw) | **3/3 Bit-Identical** |
| Elevated `cameras[]` (`prop_robot_mv6`) | **1024** | 6 | — | **267.49 s** raw | — | ~31.5 GiB | 5.34M V / 11.08M F raw | **Bit-Identical** |
