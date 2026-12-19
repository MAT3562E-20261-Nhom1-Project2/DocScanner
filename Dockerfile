# Một image chứa cả backend (Flask) và frontend (file tĩnh do Flask phục vụ).
#   docker build -t docscanner .
#   docker run --rm -p 5000:5000 docscanner
# rồi mở http://localhost:5000
FROM python:3.12-slim

# opencv-python cần libGL và glib dù chạy không có màn hình
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

COPY src/ src/
COPY web/ web/

RUN useradd --create-home appuser
USER appuser

EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--threads", "4", "--timeout", "120", \
     "--chdir", "web/backend", "app:app"]
