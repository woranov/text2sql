FROM runpod/base:1.0.3-cuda1281-ubuntu2404
# let vllm install the torch version it wants
# FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

ENV DATA_ROOT=/workspace \
    QDRANT_PATH=/workspace/qdrant_storage \
    QDRANT_URL=http://localhost:6333 \
    HF_HOME=/workspace/hf_cache

WORKDIR /app

COPY --from=qdrant/qdrant:latest /qdrant /opt/qdrant

RUN pip install --no-cache-dir huggingface_hub hf_transfer vllm \
    --extra-index-url https://download.pytorch.org/whl/cu128

COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh

EXPOSE 8000 8888 6333

CMD ["/bin/bash", "/app/run.sh"]
