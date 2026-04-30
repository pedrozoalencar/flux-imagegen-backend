"""Smoke test pra Flux schnell + ComfyUI RunPod serverless endpoint.

Verifica:
1. Endpoint responde
2. Cold start funciona (~5-10min na primeira request)
3. Warm gen funciona (~5-15s @ 1024x1536, 4 steps)
4. PNG output válido

Usage:
    export RUNPOD_API_KEY=rpa_xxx
    export RUNPOD_FLUX_ENDPOINT=https://api.runpod.io/v2/<id>/runsync
    python smoke_test.py

Espelha tools/wan22-animate-backend/smoke_test.py.
"""
from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        default="A full-body portrait of an adult male protagonist, mid-30s slim athletic build, "
                "dark trench coat, neutral relaxed pose, three-quarter side view, "
                "western stylized realistic 2D painted illustration, Disco Elysium style, "
                "chroma green background, NOT anime, NOT cartoon"
    )
    parser.add_argument(
        "--negative",
        default="anime, manga, chibi, cartoon, photorealistic, 3D render, watermark, distorted anatomy"
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--workflow", default="txt2img_basic")
    parser.add_argument("--output", default="smoke_test_output.png")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    # Path setup pra import sibling client/
    repo_root = Path(__file__).parent.parent
    sys.path.insert(0, str(repo_root / "flux-imagegen-frontend"))

    from client.runpod_api import call_flux_imagegen

    print(f"=== Flux schnell + ComfyUI Smoke Test ===")
    print(f"Workflow: {args.workflow}")
    print(f"Prompt: {args.prompt[:100]}...")
    print(f"Size: {args.width}x{args.height}")
    print(f"Seed: {args.seed}, Steps: {args.steps}")
    print(f"Output: {args.output}")
    print()

    t0 = time.time()
    print("Submitting request...")

    try:
        result = call_flux_imagegen(
            workflow=args.workflow,
            prompt=args.prompt,
            negative_prompt=args.negative,
            width=args.width,
            height=args.height,
            seed=args.seed,
            steps=args.steps,
            timeout=args.timeout,
        )
    except Exception as e:
        print(f"FAIL: {e}")
        sys.exit(1)

    total_time = time.time() - t0

    # Decode + save PNG
    png_b64 = result.get("png_b64")
    if not png_b64:
        print(f"FAIL: no png_b64 in response: {result}")
        sys.exit(1)

    output_bytes = base64.b64decode(png_b64)
    Path(args.output).write_bytes(output_bytes)

    print()
    print("=== Result ===")
    print(f"Total wall time: {total_time:.1f}s")
    print(f"Backend execution: {result.get('execution_time_s', '?')}s")
    print(f"Output size: {len(output_bytes) / 1024:.0f} KB")
    print(f"Output saved: {args.output}")
    print(f"Resolved seed: {result.get('seed')}")
    print()
    print("✓ PASS")


if __name__ == "__main__":
    main()
