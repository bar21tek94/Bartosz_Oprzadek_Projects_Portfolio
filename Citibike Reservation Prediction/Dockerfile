# Obraz API prognozy popytu. Wersja Pythona ma odpowiadać wersji, na której uczono modele (models/metadata.json).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# LightGBM wymaga biblioteki OpenMP (libgomp), której nie ma w obrazie slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# najpierw zależności (warstwa cache'owana, dopóki requirements-api.txt się nie zmieni)
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY config/ config/
COPY src/ src/
COPY api/ api/
COPY models/ models/

# aplikacja nie potrzebuje praw administratora
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]