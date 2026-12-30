# CPU image for reproducing the paper from the released counts.
# The study itself ran with Python 3.10.17; the GPU rerun is not containerised
# (see README.md, "Rerun the experiments").
FROM python:3.10.17-slim-bookworm

ENV VIRTUAL_ENV=/opt/venv \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1
RUN python -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY requirements-analysis.txt /tmp/requirements-analysis.txt
RUN pip install --no-cache-dir -r /tmp/requirements-analysis.txt

# A non-root user, so files written to a mounted checkout keep your ownership.
RUN groupadd --gid 1000 crelt && useradd --uid 1000 --gid 1000 --create-home crelt
WORKDIR /crelt
COPY --chown=crelt:crelt . /crelt
USER crelt

CMD ["./reproduce.sh"]
