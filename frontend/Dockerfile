# Serves the pre-built Vite production bundle (frontend/dist) to avoid
# flaky in-container npm registry timeouts.
# Rebuild dist on host after frontend changes: cd frontend && npm run build
FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY dist /usr/share/nginx/html

EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
