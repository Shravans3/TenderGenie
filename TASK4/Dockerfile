
FROM python:3.15-slim

WORKDIR /app
# Copy dependency list first
COPY TASK4/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt


# Copy application code
COPY TASK3/main3.py .


# Create a non-root user
RUN useradd --create-home --shell /bin/bash appuser

# Switch to non-root user
USER appuser

# Start FastAPI using Uvicorn
CMD ["uvicorn", "main3:app", "--host", "0.0.0.0", "--port", "8000"]