# VoiceGuard: reproducible container. Base image pinned to an exact patch
# release; Python deps are hash-locked (amd64 + arm64 wheels).
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes --no-deps --only-binary=:all: -r requirements.lock

COPY pyproject.toml ./
COPY config ./config
COPY src ./src
COPY tests ./tests
COPY data/sample ./data/sample

RUN useradd --create-home --uid 10001 app && mkdir -p /app/reports /app/data && chown -R app /app
USER app

# Default: generate one day of traffic (100k calls), audit, evaluate, report.
ENTRYPOINT ["python", "-m", "voiceguard"]
CMD ["run", "--n", "100000"]
