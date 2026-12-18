# Image for the run_python tool of H-tools (bench/sandbox.py, backend "docker").
#   docker build -t bench-sandbox:1 bench/sandbox_image
# Only the calculation packages; nothing of the benchmark is copied in. Versions match the bench-sandbox conda env.
FROM python:3.11-slim
RUN pip install --no-cache-dir numpy==2.4.6 scipy==1.17.1 sympy==1.14.0 pint==0.25.3
# run as an unprivileged user with no home directory to write to
USER 65534:65534
WORKDIR /work
