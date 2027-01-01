# Build the native wheel in a separate stage to keep compilers out of the runtime image.
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake ninja-build && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY core/ core/
RUN pip wheel --no-deps --wheel-dir /wheels ./core

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENCV_IO_MAX_IMAGE_PIXELS=8294400
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libxrender1 libxext6 libsm6 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# The container imports Calypso from /app. Install only its dependencies here.
RUN grep -v '^-e ' requirements.txt > /tmp/deps.txt && pip install --no-cache-dir -r /tmp/deps.txt
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl
COPY --chown=10001:10001 calypso/ calypso/
USER 10001:10001
RUN python -m calypso info
EXPOSE 8000
CMD ["python", "-m", "calypso.browser_camera", "--host", "0.0.0.0"]
