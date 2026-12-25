FROM python:3.12-slim@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa AS builder
WORKDIR /src
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
COPY . /app
FROM anchore/syft:v1.14.0@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS sbom
COPY --from=builder /install /scan
RUN ["/syft", "dir:/scan", "-o", "spdx-json=/sbom.json"]
FROM anchore/grype:v0.82.0@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS scan
COPY --from=sbom /sbom.json /sbom.json
RUN ["/grype", "sbom:/sbom.json", "--fail-on", "critical"]
FROM gcr.io/distroless/python3-debian12@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
LABEL org.opencontainers.image.title="service" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.source="https://example.com/service"
WORKDIR /app
COPY --from=scan /sbom.json /sbom.json
COPY --from=builder /install /usr/local
COPY --from=builder /app /app
USER nonroot
HEALTHCHECK CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/')"]
CMD ["app.py"]
