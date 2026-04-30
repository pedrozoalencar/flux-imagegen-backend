#!/bin/bash
# Build + push da imagem Flux schnell + ComfyUI image gen backend pra Docker Hub.
#
# Pre-req:
#   - Docker Desktop instalado e rodando
#   - docker login feito (na sua conta Docker Hub)
#
# Uso:
#   DOCKER_USER=seu_user_dockerhub ./build.sh [tag]
#
# Espelha tools/wan22-animate-backend/build.sh.
set -e

DOCKER_USER="${DOCKER_USER:?DOCKER_USER env var precisa estar setado (seu username Docker Hub)}"
TAG="${1:-latest}"
IMAGE="${DOCKER_USER}/flux-imagegen-runpod:${TAG}"

echo "============================================"
echo "Building Flux schnell image gen backend"
echo "============================================"
echo "Image: $IMAGE"
echo "Esperado: ~25-35GB (NVIDIA NGC base + ComfyUI + Flux schnell)"
echo "Build time: ~10-15 min (network bound, downloads Flux schnell ~12GB + CLIP encoders)"
echo "Push time: ~15-60 min (depende network)"
echo "License: Apache 2.0 (free commercial forever)"
echo ""

cd "$(dirname "$0")"

echo "[1/2] docker build..."
docker build --progress=plain -t "$IMAGE" .

echo ""
echo "[2/2] docker push..."
docker push "$IMAGE"

echo ""
echo "✓ Done. Image disponível em Docker Hub: $IMAGE"
echo ""
echo "Próximo: criar serverless endpoint no RunPod usando essa image."
echo "Veja: tools/flux-imagegen-backend/README.md → §3 'Criar RunPod endpoint'"
