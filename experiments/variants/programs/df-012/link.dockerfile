FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build
FROM node:20-alpine
WORKDIR /app
COPY --from=build /app/build ./dist
COPY package.json package-lock.json ./
RUN npm ci --only=production
USER node
HEALTHCHECK CMD wget -qO- http://localhost:3000/ || exit 1
CMD ["node", "dist/index.js"]
