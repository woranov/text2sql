FROM runpod/base:1.0.3-cuda1290-ubuntu2404

RUN apt-get update --yes && \
    apt-get install --yes --no-install-recommends cuda-compat-12-8 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ENV DATA_ROOT=/workspace \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    FASTEMBED_CACHE_PATH=/workspace/fastembed_cache \
    HF_HOME=/workspace/hf_cache \
    QDRANT_PATH=/workspace/qdrant_storage \
    QDRANT_URL=http://127.0.0.1:6333

WORKDIR /app

COPY --from=qdrant/qdrant:v1.18.1@sha256:45f8e3ddc2570a4d029877e1b5ec1045c19b3852b4e22a55c7f43b05aea0ca89 /qdrant /opt/qdrant

# FastEmbed uses the GPU build of ONNX Runtime in this image.
RUN pip uninstall -y onnxruntime onnxruntime-gpu && \
    pip install --no-cache-dir fastembed && \
    pip uninstall -y onnxruntime && \
    pip install --no-cache-dir onnxruntime-gpu

RUN pip install --no-cache-dir \
    https://github.com/vllm-project/vllm/releases/download/v0.22.0/vllm-0.22.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl \
    --extra-index-url https://download.pytorch.org/whl/cu129

# SFT/QLoRA stack. vLLM owns the CUDA-specific torch installation above; these
# pins make the training environment reproducible without adding GPU-only
# dependencies to the project's pyproject.toml.
RUN pip install --no-cache-dir \
    transformers==5.9.0 \
    trl==1.8.0 \
    peft==0.19.1 \
    accelerate==1.12.0 \
    bitsandbytes==0.49.2 \
    datasets==4.8.3 \
    wandb==0.28.0

# Qwen3.5 uses gated linear-attention layers. The Transformers fallback is
# substantially slower and more memory hungry at the 25k-token training tail.
RUN pip install --no-cache-dir "flash-linear-attention[cuda]==0.5.2" && \
    MAX_JOBS=4 pip install --no-cache-dir --no-build-isolation causal-conv1d==1.6.2.post1

# pip sees onnxruntime-gpu as a different package from FastEmbed's CPU dependency.
RUN python -c "import onnxruntime as ort; assert 'CUDAExecutionProvider' in ort.get_available_providers()" && \
    dependency_check_output="$(pip check 2>&1 || true)" && \
    printf '%s\n' "$dependency_check_output" && \
    unexpected_dependency_errors="$(printf '%s\n' "$dependency_check_output" | sed '/^fastembed .* requires onnxruntime, which is not installed\.$/d')" && \
    test -z "$unexpected_dependency_errors"

COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh

EXPOSE 8888

CMD ["/bin/bash", "/app/run.sh"]
