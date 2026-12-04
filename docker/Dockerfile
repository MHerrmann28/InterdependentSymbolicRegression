FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/isr

WORKDIR /isr

COPY requirements.txt .
RUN pip install -r requirements.txt

ARG UID=1000
ARG GID=1000
RUN groupadd --gid ${GID} isr \
 && useradd --uid ${UID} --gid ${GID} --create-home --shell /usr/sbin/nologin isr \
 && chown isr:isr /isr

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY --chown=isr:isr . .

USER isr

ENTRYPOINT ["python", "fitfunc.py"]