FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PANELPRESS_HOST=0.0.0.0 \
    PANELPRESS_PORT=8090 \
    PANELPRESS_PROJECTS_DIR=/app/projects \
    PANELPRESS_CONFIG=/app/studio.yaml \
    PANELPRESS_LOCAL_CONFIG=/app/config/studio.local.yaml

WORKDIR /app

COPY pyproject.toml ./

RUN python -c "import subprocess, sys, tomllib; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', 'hatchling>=1.25.0', 'fastapi==0.165.0', 'opentelemetry-api==1.45.2', *deps])"

COPY studio.yaml README.md LICENSE ./
COPY fonts/ ./fonts/
COPY scripts/ ./scripts/
COPY src/ ./src/

RUN pip install --no-cache-dir --no-build-isolation --no-deps . \
    && mkdir -p /app/projects /app/config

EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PANELPRESS_PORT', '8090'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=3)" || exit 1

CMD ["panelpress", "--host", "0.0.0.0", "--port", "8090"]
