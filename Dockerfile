# Flux schnell + ComfyUI image gen serverless backend para RunPod.
#
# Espelha tools/wan22-animate-backend pattern (NVIDIA NGC base + handler).
# Flux schnell (Apache 2.0) é free commercial forever — escolhido pra
# evitar Flux dev's $1k/mo commercial license.
#
# Modelo: black-forest-labs/FLUX.1-schnell (~12GB)
# License: Apache 2.0 (free commercial, zero ongoing fees)
# Quality: 8/10 stylized illustration (Disco Elysium / Wartales / Last Night style)
# Inference: 1-4 steps, ~5-10s warm em RTX 4090
#
# Workflows (ComfyUI JSON):
# - txt2img_basic.json: prompt → image (use case: prototype gen)
# - txt2img_ipadapter.json: prompt + reference image (style transfer)
# - txt2img_controlnet_pose.json: prompt + stick figure pose
# - txt2img_pulid.json: prompt + face reference (identity preservation)
#
# Build:
#   docker build -t youraccount/flux-imagegen-runpod:latest .
#   docker push youraccount/flux-imagegen-runpod:latest
#
# Image size esperado: ~25-35GB (NVIDIA base + ComfyUI + Flux schnell + LoRAs)

FROM nvcr.io/nvidia/pytorch:24.10-py3

WORKDIR /workspace

# 1. System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ffmpeg \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2. ComfyUI install (canonical workflow engine)
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /workspace/ComfyUI

WORKDIR /workspace/ComfyUI

# 3. ComfyUI deps + RunPod SDK
RUN pip install -r requirements.txt && \
    pip install runpod \
                huggingface_hub \
                Pillow \
                imageio

# 4. ComfyUI custom nodes pra IPAdapter + ControlNet + PuLID
# Comentado por default (pesado) — descomente se quiser na build.
# Iter 7.1.5c: enable estes pra workflows avançados.
# RUN cd custom_nodes && \
#     git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus && \
#     git clone https://github.com/Fannovel16/comfyui_controlnet_aux && \
#     git clone https://github.com/cubiq/PuLID_ComfyUI

# 5. Flux schnell BAKED dividido em layers menores
# (chunked pra evitar OOM no BuildKit exporting layers)

# 5a. Configs + tokenizer (~50MB)
RUN python -c "from huggingface_hub import snapshot_download; \
    snapshot_download(repo_id='black-forest-labs/FLUX.1-schnell', \
                       local_dir='/workspace/ComfyUI/models/diffusion_models/FLUX.1-schnell', \
                       allow_patterns=['*.json', '*.txt', '*.md'])"

# 5b. VAE separado (~340MB)
RUN python -c "from huggingface_hub import hf_hub_download; \
    hf_hub_download(repo_id='black-forest-labs/FLUX.1-schnell', \
                     filename='ae.safetensors', \
                     local_dir='/workspace/ComfyUI/models/vae')"

# 5c. CLIP text encoders (~5GB)
RUN python -c "from huggingface_hub import snapshot_download; \
    snapshot_download(repo_id='comfyanonymous/flux_text_encoders', \
                       local_dir='/workspace/ComfyUI/models/text_encoders', \
                       allow_patterns=['*.safetensors'])"

# 5d. Flux schnell main model (~12GB) — single file, layer único
RUN python -c "from huggingface_hub import hf_hub_download; \
    hf_hub_download(repo_id='black-forest-labs/FLUX.1-schnell', \
                     filename='flux1-schnell.safetensors', \
                     local_dir='/workspace/ComfyUI/models/diffusion_models/FLUX.1-schnell')"

# 7. Workflows pré-baked
COPY workflows/ /workspace/workflows/

# 8. Handler do RunPod
COPY handler.py /workspace/handler.py

# 9. HF cache pra evitar re-downloads
ENV HF_HOME=/workspace/.cache/huggingface
ENV TRANSFORMERS_CACHE=/workspace/.cache/huggingface/hub

WORKDIR /workspace

CMD ["python", "/workspace/handler.py"]
