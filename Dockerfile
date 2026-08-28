FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

COPY pyproject.toml README.md ./
RUN pip install --upgrade pip && pip install .

COPY agentkit ./agentkit
COPY ui ./ui
COPY data ./data

RUN useradd --create-home --uid 10001 agent && chown -R agent:agent /srv
USER agent

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/status').status==200 else 1)"

CMD ["uvicorn", "agentkit.api:app", "--host", "0.0.0.0", "--port", "8000"]
