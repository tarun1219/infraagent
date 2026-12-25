ARG TARGET=development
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
HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
CMD ["node", "dist/index.js"]
FROM ${TARGET} AS final
USER node
