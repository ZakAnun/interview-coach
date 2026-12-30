FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[embeddings]"
ENV SNAPSHOT_PATH=/data/snapshot.json
EXPOSE 8000
CMD ["uvicorn", "coach.main:app", "--host", "0.0.0.0", "--port", "8000"]
