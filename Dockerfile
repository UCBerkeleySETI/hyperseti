# hyperseti with CuPy for CUDA 12. Run with: docker run --gpus all -v $PWD:/data <image> findET obs.h5
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /opt/hyperseti

# Dependencies first, so code changes don't invalidate this layer
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --no-install-project --extra cuda12 --extra capnp --python 3.12

COPY hyperseti ./hyperseti
RUN uv sync --locked --no-default-groups --no-editable --extra cuda12 --extra capnp --python 3.12

ENV PATH=/opt/venv/bin:$PATH
WORKDIR /data
CMD ["findET", "--help"]
