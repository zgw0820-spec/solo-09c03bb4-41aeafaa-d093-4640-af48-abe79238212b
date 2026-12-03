FROM python:3.11-slim

# Deterministic CPU numerics and unbuffered logs.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

# Install runtime dependencies first for better image-layer caching.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy the application (fixed weights are committed under app/weights).
COPY app /app/app

# Both services run from the same image; docker-compose overrides the command
# for the prefill end.  Default command is the public decode API.
EXPOSE 8000
CMD ["uvicorn", "app.api_server:app", "--host", "0.0.0.0", "--port", "8000"]
