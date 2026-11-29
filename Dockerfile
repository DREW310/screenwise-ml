FROM python:3.12-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

WORKDIR /app

# LightGBM uses the GNU OpenMP runtime on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install locked packages first so Docker can reuse this layer after code changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev

ENTRYPOINT ["uv", "run", "--no-sync"]
CMD ["screenwise-predict", "--help"]
