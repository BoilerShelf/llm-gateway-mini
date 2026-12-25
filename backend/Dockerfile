FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# EXTRAS adds optional packages, for example EXTRAS="--extra anthropic". Empty by default.
ARG EXTRAS=""
RUN uv sync --frozen --no-dev $EXTRAS
COPY . .
EXPOSE 8000
# --no-sync keeps the packages installed above, extras included.
CMD ["uv", "run", "--no-sync", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
