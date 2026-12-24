# File: front/Dockerfile
# Description: The front alone (no model, no graphics card), self-contained: the page, the
# uploads, the cutter, the joiner. Built from the repository's root (compose: context ".").
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app/recording/src
WORKDIR /app
COPY front/requirements-front.txt .
RUN pip install -r requirements-front.txt
COPY recording/src/cutter recording/src/cutter
COPY src/cavescribe/__init__.py src/cavescribe/answers.py src/cavescribe/join.py src/cavescribe/front.py src/cavescribe/page.html src/cavescribe/
# The page's demo files (generated examples, and the readings the model made of them) and the test part's
# results, from which the page's figures are read (never typed).
COPY front/demo-files src/cavescribe/demo-files
COPY front/static src/cavescribe/static
COPY results/ours-Qwen3.5-0.8B-test-second.json results/base-Qwen3.5-0.8B-test-messages-prompt.json src/cavescribe/results/
RUN useradd --create-home --uid 10001 cavescribe
USER cavescribe
EXPOSE 8360
CMD ["uvicorn", "cavescribe.front:app", "--host", "0.0.0.0", "--port", "8360"]
