# EU Electricity Demand Forecast — API image
#
# Build:  docker build -t demandforecast .
# Run:    docker run --rm -p 8000:8000 demandforecast
#         (serves the 7-day forecast API on :8000)
#
# The container defaults to the synthetic demand generator so it runs with
# zero credentials. For real data:
#   docker run -it --rm -e ENTSOE_TOKEN=... demandforecast \
#       python -m demandforecast ingest --start 2024-01-01 --end 2025-12-31

FROM python:3.12-slim AS build
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    USE_SYNTHETIC=true \
    DATA_DIR=/app/data

WORKDIR /app
COPY --from=build /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages

# Non-root
USER app

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "demandforecast.api:app", "--host", "0.0.0.0", "--port", "8000"]
