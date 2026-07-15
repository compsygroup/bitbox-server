FROM nvidia/cuda:12.2.2-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# --------------------------------------------------------------
# Install system utilities
# --------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget curl git build-essential python3.10 python3.10-dev python3.10-venv python3-pip \
    libxml2 openssh-client git \
    && rm -rf /var/lib/apt/lists/*

# Install CUDA 11.8 alongside CUDA 12.2
RUN wget --no-check-certificate https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run
RUN sh cuda_11.8.0_520.61.05_linux.run --silent --toolkit --toolkitpath=/usr/local/cuda-11.8
RUN rm cuda_11.8.0_520.61.05_linux.run

# --------------------------------------------------------------
# Create virtual environments for different tools
# --------------------------------------------------------------
WORKDIR /envs

# Environment for CUDA 11.8
RUN python3 -m venv /envs/env_cuda118 && \
    /envs/env_cuda118/bin/pip install --no-cache-dir --upgrade pip setuptools wheel fastapi[standard] uvicorn
RUN echo 'export CUDA_HOME=/usr/local/cuda-11.8\nexport PATH=/usr/local/cuda-11.8/bin:$PATH\nexport LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH' >> /envs/env_cuda118/bin/activate

# Environment for CUDA 12.2
RUN python3 -m venv /envs/env_cuda122 && \
    /envs/env_cuda122/bin/pip install --no-cache-dir --upgrade pip setuptools wheel fastapi[standard] uvicorn
RUN echo 'export CUDA_HOME=/usr/local/cuda-12.2\nexport PATH=/usr/local/cuda-12.2/bin:$PATH\nexport LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH' >> /envs/env_cuda122/bin/activate

# --------------------------------------------------------------
# Install 3DI
# --------------------------------------------------------------

# --------------------------------------------------------------
# Set up API backend for the server
# --------------------------------------------------------------
WORKDIR /workspace