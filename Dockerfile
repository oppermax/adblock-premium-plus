FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt
RUN useradd -m -u 1000 app
COPY --chown=app src/__init__.py src/feature_engineering.py src/intel_products.py src/
COPY --chown=app serve serve
COPY --chown=app outputs/models outputs/models
USER app
ARG MODEL_VERSION=dev
ENV MODEL_VERSION=$MODEL_VERSION
EXPOSE 7860
HEALTHCHECK CMD python -c "import os, urllib.request as u; u.urlopen('http://localhost:' + os.environ.get('PORT', '7860') + '/health')"
CMD uvicorn serve.app:app --host 0.0.0.0 --port ${PORT:-7860}
