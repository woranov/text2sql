FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

RUN apt-get update --yes && \
    apt-get install --yes --no-install-recommends cuda-compat-12-8 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ENV DATA_ROOT=/workspace \
    QDRANT_PATH=/workspace/qdrant_storage \
    QDRANT_URL=http://localhost:6333 \
    HF_HOME=/workspace/hf_cache \
    FASTEMBED_CACHE_PATH=/workspace/fastembed_cache \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    VLLM_ENABLE_CUDA_COMPATIBILITY=1 \
    LD_LIBRARY_PATH=/usr/local/cuda-12.8/compat:$LD_LIBRARY_PATH

WORKDIR /app

COPY --from=qdrant/qdrant:latest /qdrant /opt/qdrant

RUN pip uninstall -y onnxruntime
RUN pip install --no-cache-dir \
    vllm \
    fastembed \
    onnxruntime-gpu \
    nvidia-cudnn-cu12

RUN ln -sf /usr/local/lib/python3.*/dist-packages/nvidia/*/lib/*.so* /usr/lib/x86_64-linux-gnu/ 2>/dev/null || true && \
    ln -sf /usr/local/lib/python3.*/site-packages/nvidia/*/lib/*.so* /usr/lib/x86_64-linux-gnu/ 2>/dev/null || true && \
    ldconfig

COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh

EXPOSE 8000 8888 6333

CMD ["/bin/bash", "/app/run.sh"]
