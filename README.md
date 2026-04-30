# Flux schnell + ComfyUI Image Gen Backend (RunPod Serverless)

RunPod serverless backend pra **Flux schnell** image generation com
**ComfyUI** workflows. Espelha o pattern de
`tools/wan22-animate-backend` e `tools/kimodo-backend`.

> **Status**: Iter 7.1.5 scaffold. Handler.py contém ComfyUI HTTP API
> integration (mais robusto que imports internos).

---

## Por que Flux schnell

User feedback (Iter 7.1.5): ChatGPT image gen sem controle (sem seed, steps,
guidance, ControlNet, LoRA). Pivot pra Flux + ComfyUI on RunPod.

**Flux schnell vs Flux dev**:

| | Flux schnell | Flux dev |
|---|---|---|
| **License** | Apache 2.0 (free commercial forever) | Non-commercial; ~$1k/mo commercial |
| Quality | 8/10 stylized | 9/10 stylized |
| Steps | 1-4 (distilled) | 30 (full) |
| Inference time | ~5-10s warm | ~15-30s warm |
| Cost RunPod | ~$0.005 warm | ~$0.02 warm |
| **Verdict** | ✓ ESCOLHIDO | ✗ Avoid (license) |

**Bottom line**: Flux schnell entrega 80% da quality de dev por 0% do custo
de license. 2026 standard pra free commercial open source image gen.

---

## Arquitetura

```
[LOCAL machine, AMD-compatible]               [RUNPOD SERVERLESS]
                                              
tools/flux-imagegen-frontend/                youraccount/flux-imagegen:latest
  generate.py CLI                             (CUDA 12.6.2, NVIDIA NGC base)
       ↓                                      ├── ComfyUI cloned
       ↓ POST /runsync                        ├── Flux schnell (~12GB)
       ↓ JSON: {                              ├── CLIP encoders + VAE
       ↓   workflow, prompt, negative,        ├── (futuro) IPAdapter + ControlNet + PuLID
       ↓   seed, steps, guidance,             └── handler.py + ComfyUI HTTP server
       ↓   width, height,                          ↓
       ↓   ipadapter_image_b64?,              [GPU inference 5-15s warm]
       ↓   controlnet_pose_b64?,              [cold start ~5-10min]
       ↓   pulid_face_b64?
       ↓ }
       ←─── png_b64 (~2-5MB) + metadata
       ↓
       ↓ Save PNG local com seed-stamped filename
       ↓
 [Manual review → pick best candidate → next iteration]
```

---

## Build + deploy

### Pré-requisitos

- Docker Desktop ou docker CLI
- Conta Docker Hub
- Conta RunPod com créditos

### 1. Build Docker image

```bash
cd tools/flux-imagegen-backend/
DOCKER_USER=youraccount ./build.sh latest
```

**Esperado**:
- Build time: ~10-15 min (download Flux schnell ~12GB + CLIP encoders)
- Image size: ~25-35GB

### 2. Push pra Docker Hub

`build.sh` já faz push. Manual: `docker push youraccount/flux-imagegen-runpod:latest`

### 3. Criar RunPod endpoint

**Via UI**:
1. https://www.runpod.io/console/serverless
2. New Endpoint → Custom Source → Docker Image
3. Image: `youraccount/flux-imagegen-runpod:latest`
4. GPU: **RTX 4090** (24GB VRAM, ~$0.44/h) — Flux schnell cabe folgado
5. Min Workers: **0** (scale-to-zero)
6. Max Workers: **3** (auto-scale)
7. Idle Timeout: **30s**
8. Execution Timeout: **300s** (5min — gen + cold start)
9. FlashBoot: **enabled**

### 4. Configurar local frontend

```bash
cd tools/flux-imagegen-frontend/
cp env.example .env
# Editar .env:
#   RUNPOD_API_KEY=rpa_xxx
#   RUNPOD_FLUX_ENDPOINT=https://api.runpod.io/v2/<id>/runsync
```

---

## Smoke test

```bash
cd tools/flux-imagegen-backend/

export RUNPOD_API_KEY=rpa_xxx
export RUNPOD_FLUX_ENDPOINT=https://api.runpod.io/v2/<id>/runsync

python smoke_test.py --output smoke_test.png
```

**Esperado** (cold start):
- Wall time: ~5-10 min
- Output: `smoke_test.png` 1024x1536, ~2-5MB

**Esperado** (warm):
- Wall time: ~10-30s
- Mesmo output quality

---

## API Reference

### Request

```json
{
  "input": {
    "workflow": "txt2img_basic",
    "prompt": "western stylized realistic 2D...",
    "negative_prompt": "anime, manga, chibi, ...",
    "width": 1024,
    "height": 1536,
    "seed": -1,
    "steps": 4,
    "guidance_scale": 0.0,
    "sampler": "euler",
    "scheduler": "simple",
    "ipadapter_image_b64": null,
    "controlnet_pose_b64": null,
    "pulid_face_b64": null,
    "lora_names": []
  }
}
```

### Response (success)

```json
{
  "png_b64": "iVBORw0KGgo...",
  "width": 1024,
  "height": 1536,
  "seed": 1234567890,
  "execution_time_s": 8.5,
  "model": "FLUX.1-schnell",
  "workflow": "txt2img_basic"
}
```

### Response (error)

```json
{
  "error": "ComfyUI workflow rejected: ...",
  "details": "...stack trace...",
  "execution_time_s": 2.4
}
```

---

## Workflows disponíveis

`workflows/` contém JSONs versionados:

### `txt2img_basic.json` (atual MVP)

- Pure text-to-image
- Sem reference image, sem ControlNet, sem PuLID
- Fastest workflow
- Use case: explorar prompt design + seed sweeps

### Futuro Iter 7.1.5c (placeholders)

- `txt2img_ipadapter.json` — IP-Adapter Plus pra style transfer da reference
- `txt2img_controlnet_pose.json` — ControlNet OpenPose pra pose control
- `txt2img_pulid.json` — PuLID pra face/identity preservation sem training

Pra ativar workflows avançados, descomentar custom_nodes no Dockerfile,
rebuild + push.

---

## Cost estimates

| Resolução | Steps | Warm | Cold | Per session 30 candidates |
|---|---|---|---|---|
| 1024x1536 | 4 (schnell) | ~$0.005 | ~$0.05 | ~$0.20-0.30 |
| 1024x1024 | 4 | ~$0.004 | ~$0.05 | ~$0.15-0.25 |
| 1024x1536 | 1 (turbo) | ~$0.002 | ~$0.05 | ~$0.10-0.15 |

**MVP estimate** (gen reference sprite v1, 30 candidates): ~$0.30.

---

## Troubleshooting

### Build fails ao baixar Flux schnell

**Sintoma**: `huggingface_hub` timeout ou `OSError: ... not found`.

**Fix**:
1. Some HF gated models require auth: `HF_TOKEN=hf_xxx docker build ...`
2. Network timeout: retry build, layers cacheam.

### Handler retorna `error: ComfyUI workflow rejected`

**Sintoma**: ComfyUI server não aceitou o workflow JSON.

**Fix**:
1. Validar workflow JSON manualmente abrindo ComfyUI local + carregar.
2. Check node IDs match handler patches.
3. Update workflows após bumps do ComfyUI upstream.

### Cold start > 10 min

**Causa**: Docker image pull + ComfyUI HTTP startup + Flux model load.

**Fix**:
1. Pre-warm worker mantendo idle_timeout maior (1-2 min).
2. Multi-stage Dockerfile reduz image size.

### OOM error em gen 1024x1536

**Causa**: VRAM insuficiente pra Flux schnell + workflow complexo.

**Fix**:
1. Try Flux schnell 1024x1024 (smaller).
2. Use `--lowvram` flag no ComfyUI startup.
3. Upgrade GPU pra RTX 6000 Ada (48GB).

### `RUNPOD_FLUX_ENDPOINT not set`

`.env` não loaded. Veja
[`tools/flux-imagegen-frontend/README.md`](../flux-imagegen-frontend/README.md).

---

## Referências

- Flux schnell HuggingFace: https://huggingface.co/black-forest-labs/FLUX.1-schnell
- Flux license (Apache 2.0): https://github.com/black-forest-labs/flux/blob/main/model_licenses/LICENSE-FLUX1-schnell
- ComfyUI: https://github.com/comfyanonymous/ComfyUI
- ComfyUI HTTP API: https://github.com/comfyanonymous/ComfyUI/wiki
- RunPod docs: https://docs.runpod.io/serverless/
- Pipeline canon: [`docs/character-animation/README.md`](../../docs/character-animation/README.md)
- RunPod pattern: [`docs/runpod-serverless-pattern.md`](../../docs/runpod-serverless-pattern.md)
- Frontend bridge: [`tools/flux-imagegen-frontend/`](../flux-imagegen-frontend/)
- Sibling pattern: [`tools/kimodo-backend/`](../kimodo-backend/) + [`tools/wan22-animate-backend/`](../wan22-animate-backend/)
