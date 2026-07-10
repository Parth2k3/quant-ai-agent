# AlphaDesk application image (API + dashboard share it; compose supplies
# the command, so no CMD is defined here).
FROM python:3.11-slim

WORKDIR /app

# Layer caching: dependencies change far less often than source code, so
# copy and install requirements before copying the package.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY alphadesk/ /app/alphadesk/

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1
