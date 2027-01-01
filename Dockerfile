FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir .
VOLUME ["/app/data", "/app/results", "/app/models"]
ENTRYPOINT ["press-rip"]
CMD ["run"]
