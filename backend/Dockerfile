FROM python:3.12-slim

# Set working directory
WORKDIR /app


RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    libsndfile1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

    
RUN pip install --no-cache-dir --upgrade pip setuptools wheel


COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt


COPY app /app


ENV UPLOAD_DIR=/app/uploads
ENV RESULTS_DIR=/app/results
RUN mkdir -p /app/uploads /app/results


EXPOSE 8000


CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
