FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
RUN mkdir -p /app/artifacts/forecast \
    && useradd --system --uid 10001 --create-home supplyiq \
    && chown -R supplyiq:supplyiq /app

USER supplyiq

EXPOSE 8000 8501

