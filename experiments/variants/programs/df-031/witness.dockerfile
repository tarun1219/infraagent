FROM python:3.12-slim AS build
WORKDIR /src
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
COPY . /app
FROM gcr.io/distroless/python3-debian12
WORKDIR /app
COPY --from=build /install /usr/local
COPY --from=build /app /app
USER nonroot
HEALTHCHECK CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/')"]
CMD ["app.py"]
