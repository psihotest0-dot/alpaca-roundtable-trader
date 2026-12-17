# Python 3.15 is the version the project is developed and tested on (CI, the image, the
# local venv; docs/decisions.md, 2026-11-13). Move the tag to another minor only together
# with CI and poetry.lock: every locked package must have a wheel for it (pandas 2.x and
# pydantic-core before 2.50 had none for 3.15, which is why PR #25 failed).
FROM python:3.15-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Same Poetry version CI uses and the one that writes poetry.lock (2.5.1 since 2026-12-17; 1.8.2
# before), so the image, CI and the lock agree. The base image
# brings its own setuptools (79.x), which has a known vulnerability fixed in 83.0.0 and is not
# in poetry.lock, so the dependency check never sees it: the floor is set here.
RUN pip install "poetry==2.5.1" "setuptools>=83.0.0"

# Dependencies first: this layer is rebuilt only when pyproject.toml or poetry.lock change.
COPY pyproject.toml poetry.lock ./

# Runtime dependencies only. The dev group (pytest, ruff, mypy, safety) stays out of the image.
RUN poetry config virtualenvs.create false && \
    poetry install --only main --no-root --no-interaction --no-ansi

# Application source. .dockerignore keeps .env, var/, venv/ and caches out of the build context.
COPY . .

# Install the project itself (src/trading_system) without touching the dependencies again.
RUN poetry install --only-root --no-interaction --no-ansi

# var/ holds the SQLite database, logs and the local vector store. It is git-ignored and
# excluded from the build context, so create it; `alembic upgrade head` needs it to exist.
RUN mkdir -p /app/var

# Run as an ordinary user, not as root: a bug or a bad dependency then cannot write over the
# image, only into /app/var (the database, the log, the heartbeat). A new volume mounted there
# takes this ownership; a volume created while the image still ran as root needs a one-time
# `chown -R 10001:10001` (see docs/operations.md).
RUN groupadd --system --gid 10001 trader \
    && useradd --system --uid 10001 --gid trader --create-home --shell /usr/sbin/nologin trader \
    && chown -R trader:trader /app/var
USER trader

CMD ["python", "-m", "trading_system"]
