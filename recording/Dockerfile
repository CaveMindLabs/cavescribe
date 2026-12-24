# File: recording/Dockerfile
# Description: The recording part's container: Python 3.14 on Debian trixie, the same on Intel or AMD (linux/amd64) and on ARM (linux/arm64).
#
# Built and run through scripts/recording/*.sh (compose.yml, service "recording").
# The code is bind-mounted at /repo, so an edit applies without a rebuild;
# only the dependencies live in the image. At run time the container has no
# network (compose: network_mode none): nothing it reads can leave the
# machine.

# python:3.14.10-slim-trixie, multi-architecture index, read on Docker Hub
# 2026-11-29.
FROM python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

# Fonts for the synthetic chat pages (English, French, Traditional Chinese):
# Noto Sans CJK carries the Traditional Chinese faces (index 3 of
# NotoSansCJK-Regular.ttc) and Latin; DejaVu a second Latin face. Versions
# pinned (Debian trixie, read 2026-11-29): a font change would move the
# synthetic pixels and, with them, the golden manifests.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      fonts-noto-cjk=1:20240730+repack1-1 \
      fonts-dejavu-core=2.37-8 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: -r /tmp/requirements.lock \
 && rm /tmp/requirements.lock

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/repo/recording/src \
    HOME=/tmp

WORKDIR /repo/recording
