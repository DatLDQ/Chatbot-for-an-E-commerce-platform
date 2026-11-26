FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV DB_PATH=/data/chat.db TENANTS_DIR=/data/tenants
# Lan dau: copy shop demo vao volume neu chua co
CMD ["sh", "-c", "mkdir -p /data/tenants && [ -d /data/tenants/hathyo ] || cp -r tenants/hathyo /data/tenants/; uvicorn backend_rag:app --host 0.0.0.0 --port 8000 --proxy-headers"]
