# 2026-12-29 복구본. 배포본 v27과 같은 구성 (/app 에 서버, /app/business-app 에 대시보드)
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY spikes/a-live-ar/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY spikes/a-live-ar/server.py spikes/a-live-ar/shop.py spikes/a-live-ar/autopoints.py spikes/a-live-ar/i18n.py spikes/a-live-ar/studio.html spikes/a-live-ar/lashcomp.py spikes/a-live-ar/live.js spikes/a-live-ar/index.html spikes/a-live-ar/design.css ./
COPY spikes/a-live-ar/presets ./presets
COPY business-app/index.html business-app/modern.css business-app/canada.js ./business-app/
CMD ["python", "server.py", "8787"]
