FROM python:3.9-slim

# avoid python buffering issues
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# install system dependencies required for av / ffmpeg / aiortc
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    libavcodec-dev \
    libavformat-dev \
    libavdevice-dev \
    libavutil-dev \
    libavfilter-dev \
    libswscale-dev \
    libswresample-dev \
    pkg-config \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

COPY requirements.txt /code/requirements.txt

# upgrade pip first
RUN pip install --upgrade pip

# install python deps
RUN pip install --no-cache-dir -r /code/requirements.txt

# copy rest of the app
COPY . /code

# # HuggingFace / Streamlit / FastAPI compatible
# EXPOSE 7860

# CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]

# Cloud Run expects the app to listen on the PORT environment variable
EXPOSE 8080

# Overwrite the CMD to use the environment variable
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]