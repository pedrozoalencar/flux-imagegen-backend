"""RunPod serverless handler pra Flux schnell + ComfyUI image gen.

Recebe payload do frontend bridge (flux-imagegen-frontend/generation_remote.py),
roda ComfyUI workflow no GPU, retorna PNG base64-encoded.

Espelha o pattern de tools/wan22-animate-backend/handler.py.

Payload de entrada (JSON):
    {
        "input": {
            "workflow": "txt2img_basic",      # ID do workflow JSON em /workspace/workflows/
            "prompt": "western stylized realistic 2D, ...",
            "negative_prompt": "anime, manga, ...",
            "width": 1024,
            "height": 1536,
            "seed": -1,                        # -1 = random
            "steps": 4,                        # Flux schnell otimizado pra 1-4 steps
            "guidance_scale": 0.0,             # Flux schnell distilled (não precisa CFG)
            "sampler": "euler",
            "scheduler": "simple",
            "ipadapter_image_b64": null,       # opcional, IP-Adapter reference
            "controlnet_pose_b64": null,       # opcional, ControlNet pose
            "lora_names": [],                  # opcional, lista de LoRAs a aplicar
            "pulid_face_b64": null             # opcional, PuLID face reference
        }
    }

Resposta:
    {
        "png_b64": "...",                      # PNG binary base64-encoded
        "width": 1024,
        "height": 1536,
        "seed": 42,                            # seed used (resolved se -1)
        "execution_time_s": 8.5,
        "model": "FLUX.1-schnell"
    }

Em erro:
    {
        "error": "stderr message",
        "details": "..."
    }
"""
from __future__ import annotations

import base64
import json
import os
import random
import sys
import tempfile
import time
import traceback
from io import BytesIO
from pathlib import Path

import runpod

# Adiciona ComfyUI ao Python path
sys.path.insert(0, "/workspace/ComfyUI")

WORKFLOWS_DIR = Path("/workspace/workflows")

# Lazy-init ComfyUI (singleton, mantém models carregados entre requests)
_comfyui_initialized = False


def _init_comfyui():
    """One-time ComfyUI initialization. Loads models, prepares execution context."""
    global _comfyui_initialized
    if _comfyui_initialized:
        return
    print("[handler] Initializing ComfyUI (one-time cold)...")
    t0 = time.time()
    # Import ComfyUI internals
    # NOTA: API exata pode variar conforme upstream evolui. Validar com smoke_test.py.
    try:
        import execution
        import server
        # ComfyUI normally runs as HTTP server. Pra serverless, usamos execution direta.
        # Veja docs: https://github.com/comfyanonymous/ComfyUI/wiki/Embedded-Workflow-API
    except ImportError as e:
        raise RuntimeError(f"ComfyUI imports falharam: {e}")
    _comfyui_initialized = True
    print(f"[handler] ComfyUI ready in {time.time()-t0:.1f}s")


def _load_workflow(workflow_id: str) -> dict:
    """Carrega workflow JSON do disk."""
    workflow_path = WORKFLOWS_DIR / f"{workflow_id}.json"
    if not workflow_path.exists():
        available = [f.stem for f in WORKFLOWS_DIR.glob("*.json")]
        raise ValueError(
            f"Workflow '{workflow_id}' não existe. "
            f"Disponíveis: {available}"
        )
    with open(workflow_path) as f:
        return json.load(f)


def _patch_workflow(
    workflow: dict,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    guidance_scale: float,
    sampler: str,
    scheduler: str,
    ipadapter_image_path: str | None = None,
    controlnet_pose_path: str | None = None,
    lora_names: list[str] | None = None,
    pulid_face_path: str | None = None,
) -> dict:
    """Patch workflow JSON nodes com inputs do user.

    NOTA: depende da estrutura exata dos workflow JSONs versionados. Cada
    workflow tem nodes com IDs convencionados (ex: "node_prompt", "node_seed",
    "node_sampler"). Helper procura por title ou id e substitui inputs.
    """
    # Por enquanto, helper genérico simples. Workflows específicos podem precisar
    # patch mais elaborado dependendo da estrutura de nodes.
    for node_id, node in workflow.items():
        node_title = node.get("_meta", {}).get("title", "")
        class_type = node.get("class_type", "")
        inputs = node.get("inputs", {})

        # Patch CLIPTextEncode positive prompt
        if class_type == "CLIPTextEncode" and "positive" in node_title.lower():
            inputs["text"] = prompt
        elif class_type == "CLIPTextEncode" and "negative" in node_title.lower():
            inputs["text"] = negative_prompt
        # Patch sampler params
        elif class_type in ("KSampler", "KSamplerAdvanced", "SamplerCustom"):
            if "seed" in inputs:
                inputs["seed"] = seed
            if "steps" in inputs:
                inputs["steps"] = steps
            if "cfg" in inputs:
                inputs["cfg"] = guidance_scale
            if "sampler_name" in inputs:
                inputs["sampler_name"] = sampler
            if "scheduler" in inputs:
                inputs["scheduler"] = scheduler
        # Patch latent image dims
        elif class_type == "EmptyLatentImage" or class_type == "EmptySD3LatentImage":
            inputs["width"] = width
            inputs["height"] = height

    return workflow


def _execute_workflow(workflow: dict) -> bytes:
    """Run ComfyUI workflow + retorna PNG bytes do output node.

    Usa ComfyUI's HTTP API (mais robusto que imports internals).
    """
    import requests

    # ComfyUI HTTP server (start no init se ainda não rodando)
    # Pra simplificar, assumimos ComfyUI já rodando local na porta 8188
    api_base = "http://127.0.0.1:8188"

    # Submit workflow via /prompt
    r = requests.post(f"{api_base}/prompt", json={"prompt": workflow})
    r.raise_for_status()
    body = r.json()
    prompt_id = body.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI rejected workflow: {body}")

    # Poll /history/{prompt_id} até completar
    deadline = time.time() + 300  # 5 min max per gen
    while time.time() < deadline:
        time.sleep(1)
        h = requests.get(f"{api_base}/history/{prompt_id}")
        h.raise_for_status()
        history = h.json()
        if prompt_id in history and history[prompt_id].get("status", {}).get("completed", False):
            outputs = history[prompt_id].get("outputs", {})
            # Find SaveImage output node
            for node_id, node_output in outputs.items():
                if "images" in node_output:
                    img_meta = node_output["images"][0]
                    img_url = f"{api_base}/view?filename={img_meta['filename']}&subfolder={img_meta.get('subfolder', '')}&type={img_meta.get('type', 'output')}"
                    img_response = requests.get(img_url)
                    img_response.raise_for_status()
                    return img_response.content

    raise TimeoutError("ComfyUI workflow não completou em 300s")


def handler(event: dict) -> dict:
    """Handler RunPod entrypoint."""
    inp = event.get("input", {})

    # Args obrigatórios
    workflow_id = inp.get("workflow", "txt2img_basic")
    prompt = inp.get("prompt")
    if not prompt:
        return {"error": "missing 'prompt' in input"}

    # Args opcionais com defaults (Flux schnell defaults)
    negative_prompt = inp.get("negative_prompt", "")
    width = int(inp.get("width", 1024))
    height = int(inp.get("height", 1536))
    seed = int(inp.get("seed", -1))
    if seed < 0:
        seed = random.randint(0, 2**32 - 1)
    steps = int(inp.get("steps", 4))  # Flux schnell otimizado pra 1-4
    guidance_scale = float(inp.get("guidance_scale", 0.0))  # schnell distilled
    sampler = inp.get("sampler", "euler")
    scheduler = inp.get("scheduler", "simple")

    # Optional inputs
    ipadapter_b64 = inp.get("ipadapter_image_b64")
    controlnet_pose_b64 = inp.get("controlnet_pose_b64")
    pulid_face_b64 = inp.get("pulid_face_b64")
    lora_names = inp.get("lora_names", [])

    t0 = time.time()

    try:
        _init_comfyui()

        # Load workflow JSON
        workflow = _load_workflow(workflow_id)

        # Save optional inputs to disk pra ComfyUI consumir
        with tempfile.TemporaryDirectory() as tmp:
            ipadapter_path = None
            controlnet_path = None
            pulid_path = None
            if ipadapter_b64:
                ipadapter_path = Path(tmp) / "ipadapter_ref.png"
                ipadapter_path.write_bytes(base64.b64decode(ipadapter_b64))
            if controlnet_pose_b64:
                controlnet_path = Path(tmp) / "controlnet_pose.png"
                controlnet_path.write_bytes(base64.b64decode(controlnet_pose_b64))
            if pulid_face_b64:
                pulid_path = Path(tmp) / "pulid_face.png"
                pulid_path.write_bytes(base64.b64decode(pulid_face_b64))

            # Patch workflow with inputs
            patched = _patch_workflow(
                workflow=workflow,
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                seed=seed,
                steps=steps,
                guidance_scale=guidance_scale,
                sampler=sampler,
                scheduler=scheduler,
                ipadapter_image_path=str(ipadapter_path) if ipadapter_path else None,
                controlnet_pose_path=str(controlnet_path) if controlnet_path else None,
                lora_names=lora_names,
                pulid_face_path=str(pulid_path) if pulid_path else None,
            )

            # Execute workflow
            png_bytes = _execute_workflow(patched)

        png_b64 = base64.b64encode(png_bytes).decode()
        execution_time_s = round(time.time() - t0, 2)

        return {
            "png_b64": png_b64,
            "width": width,
            "height": height,
            "seed": seed,
            "execution_time_s": execution_time_s,
            "model": "FLUX.1-schnell",
            "workflow": workflow_id,
        }

    except Exception as e:
        return {
            "error": str(e),
            "details": traceback.format_exc()[-2000:],
            "execution_time_s": round(time.time() - t0, 2),
        }


if __name__ == "__main__":
    # Start ComfyUI server em background antes do RunPod handler ativar
    # NOTA: real production setup precisa orchestrar ComfyUI startup +
    # handler. Esse esqueleto assume ComfyUI rodando paralelo.
    import subprocess
    print("[handler] Starting ComfyUI server...")
    comfyui_proc = subprocess.Popen(
        ["python", "/workspace/ComfyUI/main.py", "--listen", "127.0.0.1", "--port", "8188"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    # Wait pra ComfyUI ficar ready (poll /system_stats)
    import requests
    for _ in range(60):
        try:
            r = requests.get("http://127.0.0.1:8188/system_stats", timeout=1)
            if r.status_code == 200:
                print("[handler] ComfyUI ready")
                break
        except Exception:
            pass
        time.sleep(2)

    runpod.serverless.start({"handler": handler})
