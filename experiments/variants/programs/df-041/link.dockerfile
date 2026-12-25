FROM nginx:1.27-alpine@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa AS build
COPY nginx.conf /etc/nginx/nginx.conf
FROM curlimages/curl:8.10.1@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb AS curl
FROM gcr.io/distroless/static-debian12@sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
LABEL org.opencontainers.image.title="service" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.source="https://example.com/service"
COPY --from=build /usr/sbin/nginx /usr/local/nginx
COPY --from=build /etc/nginx/nginx.conf /etc/nginx/nginx.conf
COPY --from=curl /usr/bin/curl /usr/bin/curl
USER nonroot
HEALTHCHECK CMD ["/usr/bin/curl", "-f", "http://localhost:8080/health"]
ENTRYPOINT ["/usr/sbin/nginx", "-g", "daemon off;"]
