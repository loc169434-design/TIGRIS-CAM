FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /usr/local/bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TIGRIS_SPEC_DIR=/app/shared-spec \
    PORT=7860

RUN useradd --uid 1000 --create-home --shell /bin/bash appuser

WORKDIR /app/backend

COPY backend/.python-version backend/pyproject.toml backend/uv.lock /app/backend/
RUN uv sync --frozen --no-dev --no-install-project

COPY shared-spec/ /app/shared-spec/
COPY backend/app/ /app/backend/app/

RUN chown -R 1000:1000 /app

USER 1000

EXPOSE 7860

CMD ["sh", "-c", "exec /app/backend/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
