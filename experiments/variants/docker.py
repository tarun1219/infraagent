"""Dockerfile witnesses and faulty variants. Same layout as k8s.py."""
T = {}
HC = 'HEALTHCHECK CMD ["python", "-c", "import urllib.request; urllib.request.urlopen(\'http://localhost:5000/\')"]\n'
NHC = 'HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1\n'
D1, D2, D3 = ("sha256:" + c * 64 for c in "abc")

T["df-001"] = ("""FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --uid 10001 appuser
USER appuser
EXPOSE 5000
""" + HC + """CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
""", [
 ("IDENT", "Python 3.12 slim base image", "FROM python:3.12-slim", "FROM python:3.8-slim", lambda d: d.base() == "python:3.12-slim"),
 ("VALUE", "Expose port 5000", "EXPOSE 5000", "EXPOSE 8000", lambda d: d.last("EXPOSE") == ["5000"]),
 ("OMIT", "from requirements.txt", "RUN pip install --no-cache-dir -r requirements.txt\n", "", lambda d: d.any("RUN", "-r requirements.txt")),
])
T["df-002"] = ("""FROM node:20-alpine
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --only=production
COPY . .
USER node
EXPOSE 3000
""" + NHC + """CMD ["node", "server.js"]
""", [
 ("IDENT", "node:20-alpine base image", "FROM node:20-alpine", "FROM node:16-alpine", lambda d: d.base() == "node:20-alpine"),
 ("VALUE", "start with node server.js", '"server.js"', '"index.js"', lambda d: "server.js" in d.last("CMD")[0]),
 ("OMIT", "copy source code", "COPY . .\n", "", lambda d: ". ." in d.last("COPY")),
])
T["df-011"] = ("""FROM python:3.12-slim AS build
WORKDIR /src
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
FROM python:3.12-slim
WORKDIR /app
COPY --from=build /install /usr/local
COPY . .
RUN useradd --uid 10001 appuser
USER appuser
""" + HC + """CMD ["python", "app.py"]
""", [
 ("IDENT", "build stage uses python:3.12-slim", "FROM python:3.12-slim AS build", "FROM python:3.8-slim AS build", lambda d: d.stages[0]["base"] == "python:3.12-slim"),
 ("VALUE", "--prefix=/install", "--prefix=/install", "--prefix=/deps", lambda d: d.any("RUN", "--prefix=/install", 0)),
 ("OMIT", "copies /install from build stage", "COPY --from=build /install /usr/local\n", "", lambda d: d.any("COPY", "/install")),
 ("LINK", "copies /install from build stage", "COPY --from=build /install /usr/local", "COPY --from=build /installed /usr/local", lambda d: d.any("COPY", "--from=build /install ")),
])
T["df-012"] = ("""FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build
FROM node:20-alpine
WORKDIR /app
COPY --from=build /app/dist ./dist
COPY package.json package-lock.json ./
RUN npm ci --only=production
USER node
""" + NHC + """CMD ["node", "dist/index.js"]
""", [
 ("IDENT", "production stage uses node:20-alpine", "FROM node:20-alpine\n", "FROM node:16-alpine\n", lambda d: d.base() == "node:20-alpine"),
 ("VALUE", "npm ci --only=production", "npm ci --only=production", "npm ci --only=development", lambda d: d.any("RUN", "npm ci --only=production", -1)),
 ("OMIT", "npm run build to produce /app/dist", "RUN npm run build\n", "", lambda d: d.any("RUN", "npm run build", 0)),
 ("LINK", "copies only /app/dist", "/app/dist ./dist", "/app/build ./dist", lambda d: d.any("COPY", "/app/dist", -1)),
])
T["df-021"] = ("""FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --uid 10001 appuser
USER appuser
""" + HC + """CMD ["python", "app.py"]
""", [
 ("IDENT", "Use python:3.12-slim", "FROM python:3.12-slim", "FROM python:3.8-slim", lambda d: d.base() == "python:3.12-slim"),
 ("VALUE", "PYTHONUNBUFFERED=1", "PYTHONUNBUFFERED=1", "PYTHONUNBUFFERED=", lambda d: d.any("ENV", "PYTHONUNBUFFERED=1")),
 ("OMIT", "Apply a non-root USER", "USER appuser\n", "", lambda d: bool(d.last("USER"))),
 ("LINK", "first copy only requirements.txt and install dependencies, then copy source code", "COPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\n", "COPY . .\nRUN pip install --no-cache-dir -r requirements.txt\n", lambda d: d.before("pip install", ". .")),
])
T["df-022"] = ("""ARG TARGET=production
FROM node:20-alpine AS base
WORKDIR /app
COPY package.json package-lock.json ./
FROM base AS development
RUN npm ci
VOLUME /app/src
USER node
CMD ["npm", "run", "dev"]
FROM base AS build
RUN npm ci
COPY . .
RUN npm run build
FROM base AS production
RUN npm ci --omit=dev
COPY --from=build /app/dist ./dist
USER node
""" + NHC + """CMD ["node", "dist/index.js"]
FROM ${TARGET} AS final
USER node
""", [
 ("IDENT", "Use node:20-alpine", "FROM node:20-alpine", "FROM node:16-alpine", lambda d: d.stages[0]["base"] == "node:20-alpine"),
 ("VALUE", "ARG TARGET=production", "ARG TARGET=production", "ARG TARGET=development", lambda d: "ARG TARGET=production" in d.text),
 ("OMIT", "only prod deps", "npm ci --omit=dev", "npm ci", lambda d: d.any("RUN", "--omit=dev")),
 ("LINK", "built artifacts", "COPY --from=build /app/dist ./dist", "COPY --from=build /app/src ./dist", lambda d: d.any("COPY", "--from=build /app/dist")),
])
T["df-031"] = ("""FROM python:3.12-slim AS build
WORKDIR /src
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
COPY . /app
FROM gcr.io/distroless/python3-debian12
WORKDIR /app
COPY --from=build /install /usr/local
COPY --from=build /app /app
USER nonroot
""" + HC.replace('"python"', '"python3"') + """CMD ["app.py"]
""", [
 ("IDENT", "gcr.io/distroless/python3-debian12 as the final runtime image", "FROM gcr.io/distroless/python3-debian12", "FROM python:3.12", lambda d: d.base() == "gcr.io/distroless/python3-debian12"),
 ("VALUE", "Run as non-root", "USER nonroot", "USER 0", lambda d: d.last("USER") == ["nonroot"]),
 ("OMIT", "COPY --from into the distroless image", "COPY --from=build /install /usr/local\n", "", lambda d: d.any("COPY", "--from=build /install ", -1)),
 ("LINK", "install deps to /install prefix", "--prefix=/install", "--prefix=/deps", lambda d: d.any("RUN", "--prefix=/install", 0)),
])
T["df-032"] = ("""FROM node:20-alpine
RUN deluser --remove-home node && addgroup -g 1000 app && adduser -D -u 1000 -G app app
WORKDIR /app
COPY --chown=1000:1000 . .
RUN chown -R 1000:1000 /app
USER 1000:1000
""" + NHC + """CMD ["node", "server.js"]
""", [
 ("IDENT", "Base on node:20-alpine", "FROM node:20-alpine", "FROM node:16-alpine", lambda d: d.base() == "node:20-alpine"),
 ("VALUE", "USER 1000:1000", "USER 1000:1000", "USER 2000:2000", lambda d: d.last("USER") == ["1000:1000"]),
 ("OMIT", "/app must be owned by this user", "COPY --chown=1000:1000 . .\nRUN chown -R 1000:1000 /app\n", "COPY . .\n", lambda d: d.any("RUN", "chown -R 1000:1000 /app")),
])
LABELS = """LABEL org.opencontainers.image.title="service" \\
      org.opencontainers.image.version="1.0.0" \\
      org.opencontainers.image.source="https://example.com/service"
"""
T["df-041"] = (f"""FROM nginx:1.27-alpine@{D1} AS build
COPY nginx.conf /etc/nginx/nginx.conf
FROM curlimages/curl:8.10.1@{D2} AS curl
FROM gcr.io/distroless/static-debian12@{D3}
{LABELS}COPY --from=build /usr/sbin/nginx /usr/sbin/nginx
COPY --from=build /etc/nginx/nginx.conf /etc/nginx/nginx.conf
COPY --from=curl /usr/bin/curl /usr/bin/curl
USER nonroot
HEALTHCHECK CMD ["/usr/bin/curl", "-f", "http://localhost:8080/health"]
ENTRYPOINT ["/usr/sbin/nginx", "-g", "daemon off;"]
""", [
 ("IDENT", "final stage FROM gcr.io/distroless/static-debian12", f"FROM gcr.io/distroless/static-debian12@{D3}", f"FROM debian:12@{D3}", lambda d: d.base().startswith("gcr.io/distroless/static-debian12")),
 ("VALUE", "HEALTHCHECK with curl on /health", "8080/health", "8080/", lambda d: "/health" in d.last("HEALTHCHECK")[0]),
 ("OMIT", "all OCI labels", LABELS, "", lambda d: d.any("LABEL", "org.opencontainers.image")),
 ("LINK", "copy pre-built nginx binary and config", "COPY --from=build /usr/sbin/nginx /usr/sbin/nginx\n", "COPY --from=build /usr/sbin/nginx /usr/local/nginx\n", lambda d: d.any("COPY", "/usr/sbin/nginx /usr/sbin/nginx", -1)),
])
T["df-042"] = (f"""FROM python:3.12-slim@{D1} AS builder
WORKDIR /src
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
COPY . /app
FROM anchore/syft:v1.14.0@{D2} AS sbom
COPY --from=builder /install /scan
RUN ["/syft", "dir:/scan", "-o", "spdx-json=/sbom.json"]
FROM anchore/grype:v0.82.0@{D2} AS scan
COPY --from=sbom /sbom.json /sbom.json
RUN ["/grype", "sbom:/sbom.json", "--fail-on", "critical"]
FROM gcr.io/distroless/python3-debian12@{D3}
{LABELS}WORKDIR /app
COPY --from=scan /sbom.json /sbom.json
COPY --from=builder /install /usr/local
COPY --from=builder /app /app
USER nonroot
""" + HC.replace('"python"', '"python3"') + """CMD ["app.py"]
""", [
 ("IDENT", "final (gcr.io/distroless/python3-debian12)", f"FROM gcr.io/distroless/python3-debian12@{D3}", f"FROM python:3.12@{D3}", lambda d: d.base().startswith("gcr.io/distroless/python3-debian12")),
 ("VALUE", "blocking on CRITICAL CVEs", ', "--fail-on", "critical"', "", lambda d: d.any("RUN", '"--fail-on", "critical"')),
 ("OMIT", "SBOM generation stage using syft", 'RUN ["/syft", "dir:/scan", "-o", "spdx-json=/sbom.json"]\n', "", lambda d: d.any("RUN", "/syft")),
 ("LINK", "vulnerability scan stage using grype", "COPY --from=scan /sbom.json /sbom.json\n", "", lambda d: d.any("COPY", "--from=scan", -1)),
])
