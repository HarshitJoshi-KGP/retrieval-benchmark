# Retrieval Benchmark - CPU base image
FROM python:3.11-slim

WORKDIR /app

# System deps for building scientific packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ src/

# Core install (extras can be layered in derived images)
RUN pip install --no-cache-dir -e .

# Default command
CMD ["retrieval-benchmark", "info"]
