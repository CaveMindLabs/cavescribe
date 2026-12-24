# File: lab/Dockerfile
# Description: The model's container: Qwen3.5, the example factories, training and measures.
#
# Stage "fonts": the recording container's own font layer, word for word (the same base and the same
# pinned packages), so Docker reuses it: Noto Sans CJK (Traditional Chinese and Latin) and DejaVu.
FROM python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604 AS fonts
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      fonts-noto-cjk=1:20240730+repack1-1 \
      fonts-dejavu-core=2.37-8 \
 && rm -rf /var/lib/apt/lists/*

# The main stage: its first five lines are the same as trilingual-request-parser's, with the same
# requirements.txt, so Docker reuses that image's layers instead of downloading about 9 GB again.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 PYTHONPATH=/work/src
WORKDIR /work
COPY requirements.txt .
RUN pip install -r requirements.txt
# Images and video frames: Qwen3.5's processors need Pillow and torchvision.
COPY requirements-vision.txt .
RUN pip install -r requirements-vision.txt
# The factories: invented names, places, amounts and dates in each language.
COPY requirements-factory.txt .
RUN pip install -r requirements-factory.txt
COPY --from=fonts /usr/share/fonts/opentype/noto /usr/share/fonts/opentype/noto
COPY --from=fonts /usr/share/fonts/truetype/dejavu /usr/share/fonts/truetype/dejavu
# Speed: the fast kernels above need Triton, and Triton needs a C compiler for its small launcher.
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
COPY requirements-speed.txt .
RUN pip install -r requirements-speed.txt
# The service: the cutter (to cut a recording into screens) and the web service with its phone page.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt
