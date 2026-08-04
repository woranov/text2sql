FROM runpod/base:1.0.3-cuda1290-ubuntu2404
# let vllm pick torch version

# FROM runpod/pytorch:1.0.3-cu1290-torch290-ubuntu2404
# FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

RUN apt-get update --yes && \
    apt-get install --yes --no-install-recommends cuda-compat-12-8 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ENV DATA_ROOT=/workspace \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    FASTEMBED_CACHE_PATH=/workspace/fastembed_cache \
    HF_HOME=/workspace/hf_cache \
    QDRANT_PATH=/workspace/qdrant_storage \
    QDRANT_URL=http://localhost:6333

WORKDIR /app

COPY --from=qdrant/qdrant:latest /qdrant /opt/qdrant

RUN pip uninstall -y onnxruntime onnxruntime-gpu || true && \
    pip install --no-cache-dir fastembed && \
    pip uninstall -y onnxruntime || true && \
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
    wandb==0.28.0 && \
    python -c "import onnxruntime as ort; providers = ort.get_available_providers(); assert 'CUDAExecutionProvider' in providers, providers" && \
    dependency_check_output="$(pip check 2>&1 || true)" && \
    printf '%s\n' "$dependency_check_output" && \
    unexpected_dependency_errors="$(printf '%s\n' "$dependency_check_output" | sed '/^fastembed .* requires onnxruntime, which is not installed\.$/d')" && \
    test -z "$unexpected_dependency_errors"

# Qwen3.5 uses gated linear-attention layers. The Transformers fallback is
# substantially slower and more memory hungry at the 25k-token training tail.
RUN pip install --no-cache-dir "flash-linear-attention[cuda]==0.5.2" && \
    MAX_JOBS=4 pip install --no-cache-dir --no-build-isolation causal-conv1d==1.6.2.post1 && \
    dependency_check_output="$(pip check 2>&1 || true)" && \
    printf '%s\n' "$dependency_check_output" && \
    unexpected_dependency_errors="$(printf '%s\n' "$dependency_check_output" | sed '/^fastembed .* requires onnxruntime, which is not installed\.$/d')" && \
    test -z "$unexpected_dependency_errors"


COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh

EXPOSE 8000 8888 6333

CMD ["/bin/bash", "/app/run.sh"]
