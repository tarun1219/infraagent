FROM node:20-alpine
RUN deluser --remove-home node && addgroup -g 1000 app && adduser -D -u 1000 -G app app
WORKDIR /app
COPY . .
USER 1000:1000
HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
CMD ["node", "server.js"]
