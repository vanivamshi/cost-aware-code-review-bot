FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY reviewbot ./reviewbot
RUN pip install --no-cache-dir .
COPY routing.json* ./
EXPOSE 8000
CMD ["reviewbot", "serve", "--port", "8000"]
