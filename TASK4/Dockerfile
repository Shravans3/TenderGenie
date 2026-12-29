FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a

WORKDIR /app
# Copy dependency list first
COPY TASK4/requirements.txt .

# Install CPU-only PyTorch and service dependencies
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    -r requirements.txt


# Copy application code
COPY TASK3/main3.py .
COPY fashion_model.py .
COPY fashion_preprocessing.py .


# Create a non-root user
RUN useradd --create-home --shell /bin/bash appuser

# Switch to non-root user
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).close()"

# Start FastAPI using Uvicorn
CMD ["uvicorn", "main3:app", "--host", "0.0.0.0", "--port", "8000"]