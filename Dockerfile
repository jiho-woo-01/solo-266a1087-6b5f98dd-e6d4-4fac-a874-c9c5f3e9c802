FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/data

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /data && \
    adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /app /data
USER appuser

EXPOSE 5000

# gunicorn 多 worker 下通过 SQLite WAL + 文件系统协调；gthread 便于并发服务
# 流式下载（单个下载内部再各自启动至多两个读取线程）。
# timeout 放宽到 300s，避免慢速浏览器的大 CSV 下载被 worker 超时中断。
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--worker-class", "gthread", \
     "--workers", "2", "--threads", "4", "--timeout", "300", "wsgi:app"]
