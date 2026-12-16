FROM python:3.12-slim

# OpenCV (pulled in by grad-cam) needs these system libraries
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# run as a non-root user
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user app.py server.py dishes.json resnet50_finetune.pt ./
COPY --chown=user static ./static

# Gradio demo (default): http://localhost:7860
ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
EXPOSE 7860 8000
CMD ["python", "app.py"]

# Custom web app instead:
#   docker run -p 8000:8000 <image> uvicorn server:app --host 0.0.0.0 --port 8000
