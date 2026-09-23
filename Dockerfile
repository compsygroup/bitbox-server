FROM nvidia/cuda:12.2.2-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# Copy corporate root CA certificate into the system trust store
COPY certadmin_netskope.pem /usr/local/share/ca-certificates/certadmin_netskope.crt
RUN chmod 644 /usr/local/share/ca-certificates/certadmin_netskope.crt && update-ca-certificates

ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
ENV CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# --------------------------------------------------------------
# System Dependencies & Build Tools
# --------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget curl git build-essential cmake g++ unzip ffmpeg \
    python3.10 python3.10-dev python3.10-venv python3-pip \
    libxml2 openssh-client ca-certificates \
    libjpeg-dev libpng-dev libtiff-dev libwebp-dev libopenexr-dev \
    libavcodec-dev libavformat-dev libswscale-dev libavutil-dev libv4l-dev \
    libxvidcore-dev libx264-dev libxine2-dev \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
    libatlas-base-dev liblapack-dev liblapacke-dev libopenblas-dev gfortran libhdf5-dev \
    libprotobuf-dev protobuf-compiler libgoogle-glog-dev \
    libgflags-dev libeigen3-dev libceres-dev libboost-all-dev \
    libtbb2 libtbb-dev libgtk2.0-dev \
    libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev freeglut3-dev libgtkglext1-dev \
    && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------------------
# Install Secondary CUDA Toolkit (CUDA 11.8)
# --------------------------------------------------------------
RUN wget --no-check-certificate https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run && \
    sh cuda_11.8.0_520.61.05_linux.run --silent --toolkit --toolkitpath=/usr/local/cuda-11.8 && \
    rm -f cuda_11.8.0_520.61.05_linux.run

# --------------------------------------------------------------
# Create Virtual Environment for 3DI (CUDA 12.2)
# --------------------------------------------------------------
WORKDIR /envs
RUN python3 -m venv /envs/env_3di && \
    /envs/env_3di/bin/pip install --no-cache-dir --upgrade pip wheel setuptools==81.0.0

# Setup Environment Activation Variables
RUN echo 'export CUDA_HOME=/usr/local/cuda-12.2' >> /envs/env_3di/bin/activate && \
    echo 'export PATH=/usr/local/cuda-12.2/bin:$PATH' >> /envs/env_3di/bin/activate && \
    echo 'export LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH' >> /envs/env_3di/bin/activate && \
    echo 'export PKG_CONFIG_PATH=/opt/opencv-4.8.1/lib/pkgconfig:$PKG_CONFIG_PATH' >> /envs/env_3di/bin/activate && \
    echo 'export OpenCV_DIR=/opt/opencv-4.8.1/lib/cmake/opencv4' >> /envs/env_3di/bin/activate

# --------------------------------------------------------------
# Install Python Dependencies for 3DI
# --------------------------------------------------------------
RUN /envs/env_3di/bin/pip install --no-cache-dir \
    torch==2.1.0 torchvision==0.16.0 triton==2.1.0 \
    --extra-index-url https://download.pytorch.org/whl/cu121

RUN /envs/env_3di/bin/pip install --no-cache-dir \
    fastapi[standard] uvicorn \
    scikit-learn==1.3.2 \
    matplotlib==3.7.5 \
    scipy==1.10.1 \
    numpy==1.24.4 \
    kornia==0.7.3 \
    scikit-image==0.21.0 \
    pandas==2.0.3 \
    ninja==1.11.1.3 \
    certifi==2024.7.4 \
    charset-normalizer==3.3.2 \
    clarabel==0.7.1 \
    cvxpy==1.5.2 \
    ecos==2.0.13 \
    fonttools==4.50.0 \
    fsspec==2025.2.0 \
    idna==3.7 \
    importlib-resources==6.4.0 \
    jinja2==3.1.4 \
    joblib==1.3.2 \
    kiwisolver==1.4.5 \
    nvidia-nccl-cu12==2.18.1 \
    nvidia-nvjitlink-cu12==12.8.61 \
    osqp==0.6.5 \
    packaging==24.0 \
    pillow==10.3.0 \
    pyparsing==3.1.2 \
    pytz==2024.1 \
    qdldl==0.1.7.post0 \
    scs==3.2.4.post1 \
    six==1.16.0 \
    threadpoolctl==3.4.0 \
    tzdata==2024.1 \
    urllib3==2.2.2 \
    zipp==3.18.1

# --------------------------------------------------------------
# Compile & Install OpenCV 4.8.1 with CUDA 12.2
# --------------------------------------------------------------
WORKDIR /tmp/opencv_build
RUN git clone --branch 4.8.1 --depth 1 https://github.com/opencv/opencv.git && \
    git clone --branch 4.8.1 --depth 1 https://github.com/opencv/opencv_contrib.git && \
    sed -i 's/if (\(weight\) != 1.0)/if (static_cast<double>(\1) != 1.0)/' opencv/modules/dnn/src/cuda4dnn/primitives/normalize_bbox.hpp && \
    sed -i 's/if (\(nms_iou_threshold\) > 0)/if (static_cast<double>(\1) > 0)/' opencv/modules/dnn/src/cuda4dnn/primitives/region.hpp && \
    mkdir build && cd build && \
    cmake -D CMAKE_BUILD_TYPE=RELEASE \
      -D CMAKE_INSTALL_PREFIX=/opt/opencv-4.8.1 \
      -D CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.2 \
      -D WITH_CUDA=ON \
      -D WITH_CUDNN=ON \
      -D OPENCV_DNN_CUDA=ON \
      -D WITH_CUBLAS=ON \
      -D CUDA_FAST_MATH=ON \
      -D ENABLE_FAST_MATH=ON \
      -D BUILD_opencv_cudacodec=OFF \
      -D OPENCV_EXTRA_MODULES_PATH=../opencv_contrib/modules \
      -D OPENCV_ENABLE_NONFREE=ON \
      -D WITH_TBB=ON \
      -D WITH_V4L=ON \
      -D WITH_QT=OFF \
      -D WITH_FFMPEG=ON \
      -D WITH_OPENGL=ON \
      -D WITH_GSTREAMER=ON \
      -D BUILD_JPEG=ON \
      -D BUILD_WEBP=ON \
      -D BUILD_PNG=ON \
      -D BUILD_TIFF=ON \
      -D OPENCV_GENERATE_PKGCONFIG=ON \
      -D OPENCV_PC_FILE_NAME=opencv4.pc \
      -D CMAKE_CXX_STANDARD=14 \
      -D BUILD_EXAMPLES=OFF \
      -D INSTALL_PYTHON_EXAMPLES=OFF \
      -D INSTALL_C_EXAMPLES=OFF \
      -D PYTHON3_EXECUTABLE=/envs/env_3di/bin/python \
      -D OPENCV_PYTHON3_INSTALL_PATH=/envs/env_3di/lib/python3.10/site-packages \
      ../opencv && \
    make -j$(nproc) && make install && ldconfig && \
    cd / && rm -rf /tmp/opencv_build

# --------------------------------------------------------------
# Install 3DI
# --------------------------------------------------------------
WORKDIR /app
RUN git clone --branch bitbox_v1 https://github.com/compsygroup/3DI.git /app_3di_tmp && \
    ln -sfn /usr/local/cuda-12.2 /usr/local/cuda && \
    export CUDACXX=/usr/local/cuda-12.2/bin/nvcc && \
    export CUDA_HOME=/usr/local/cuda-12.2 && \
    export PATH=/usr/local/cuda-12.2/bin:$PATH && \
    export LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH && \
    export PKG_CONFIG_PATH=/opt/opencv-4.8.1/lib/pkgconfig:$PKG_CONFIG_PATH && \
    export OpenCV_DIR=/opt/opencv-4.8.1/lib/cmake/opencv4 && \
    cd /app_3di_tmp/build && chmod +x builder.sh && ./builder.sh && \
    cd /app_3di_tmp/build/scripts && chmod +x compute_local_exp_coefficients.py learn_localised_bases.py produce_canonicalized_3Dlandmarks.py save_identity_and_shape.py total_variance_rec_pose.py total_variance_rec.py && \
    cd /app_3di_tmp/build && chmod +x process_video.py multiframe_from_images.py && \
    mv /app_3di_tmp/build /app/3DI && \
    rm -rf /app_3di_tmp

# --------------------------------------------------------------
# Install FacialBasis, nvdiffrast, & Models
# --------------------------------------------------------------
# Install nvdiffrast into the 3DI virtual environment
RUN git clone https://github.com/NVlabs/nvdiffrast /tmp/nvdiffrast && \
    export CUDA_HOME=/usr/local/cuda-12.2 && \
    export CUDACXX=/usr/local/cuda-12.2/bin/nvcc && \
    export PATH=/usr/local/cuda-12.2/bin:$PATH && \
    export PKG_CONFIG_PATH=/usr/local/cuda-12.2/lib/pkgconfig:$PKG_CONFIG_PATH && \
    export LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH && \
    export TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX" && \
    /envs/env_3di/bin/pip install --no-cache-dir --no-build-isolation /tmp/nvdiffrast && \
    rm -rf /tmp/nvdiffrast

# Install FacialBasis
RUN git clone https://github.com/sariyanidi/FacialBasis /app/FacialBasis && \
    chmod +x /app/FacialBasis/process_video.py /app/FacialBasis/compute_local_exp_coefficients.py && \
    sed -i -e '8i import warnings' -e '8i warnings.filterwarnings("ignore", ".*smallest subnormal.*", category=UserWarning, module="numpy.core.getlimits")' /app/FacialBasis/process_video.py

# Unpack 3DI models and download required raw assets
WORKDIR /app/3DI/models
RUN tar -xvzf lmodels.tar.gz && rm -f lmodels.tar.gz
RUN mkdir -p /app/3DI/models/raw /app/FacialBasis/data/raw && \
    wget --no-check-certificate https://raw.githubusercontent.com/Juyong/3DFace/master/Exp_Pca.bin -O /app/3DI/models/raw/Exp_Pca.bin && \
    cp /app/3DI/models/raw/Exp_Pca.bin /app/FacialBasis/data/raw/

# Install ArcFace Torch from InsightFace
RUN git clone --depth 1 https://github.com/deepinsight/insightface.git /tmp/insightface && \
    mkdir -p /app/FacialBasis/models && \
    cp -r /tmp/insightface/recognition/arcface_torch /app/FacialBasis/models/ && \
    rm -rf /tmp/insightface

# Download FacialBasis weights & checkpoints
RUN mkdir -p /app/FacialBasis/checkpoints /app/FacialBasis/models/checkpoints && \
    wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/backbone.pth -P /app/FacialBasis/checkpoints/ && \
    wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth -P /app/FacialBasis/checkpoints/ && \
    wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/sep_modelv3SP15.00combined_celeb_ytfacesresnet501e-052True139979_V2.pth -P /app/FacialBasis/checkpoints/ && \
    wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/resnet50-0676ba61.pth -P /app/FacialBasis/models/checkpoints/

# Make FacialBasis standalone by copying required runtime assets from 3DI
WORKDIR /app/FacialBasis
RUN cp /app/3DI/video_detect_* . && \
    cp /app/3DI/video_undistort . && \
    cp -r /app/3DI/configs . && \
    cp /app/3DI/models/deploy.prototxt models/ && \
    cp /app/3DI/models/res10_300x300_ssd_iter_140000_fp16.caffemodel models/ && \
    cp /app/3DI/models/haarcascade_frontalface_default.xml models/ && \
    cp /app/3DI/models/mmod_human_face_detector.dat models/ && \
    cp /app/3DI/models/opencv_face_detector* models/ && \
    cp /app/3DI/models/tf2onnx_onnx_model.onnx models/ && \
    cp -r /app/3DI/models/landmark_models models/ && \
    cp -r /app/3DI/models/dat_files models/ && \
    cp -r /app/3DI/models/MMs/ models/ && \
    cp /app/3DI/scripts/produce_canonicalized_3Dlandmarks.py .

# --------------------------------------------------------------
# Install Openface
# --------------------------------------------------------------
ENV OPENFACE_DIR=/app/OpenFace \
    OPENFACE_CONFIG_DIR=/usr/local/etc/OpenFace \
    PATH=/app/OpenFace/build/bin:${PATH}

ARG DLIB_VERSION=19.24.6
ARG OPENFACE_REF=OpenFace_2.2.0

RUN set -eux; \
    cd /tmp; \
    wget -q "https://github.com/davisking/dlib/archive/refs/tags/v${DLIB_VERSION}.tar.gz" -O dlib.tar.gz; \
    tar -xzf dlib.tar.gz; \
    rm dlib.tar.gz; \
    mkdir -p "dlib-${DLIB_VERSION}/build"; \
    cd "dlib-${DLIB_VERSION}/build"; \
    cmake .. -DCMAKE_BUILD_TYPE=Release -DDLIB_USE_CUDA=OFF; \
    make -j"$(nproc)"; \
    make install; \
    ldconfig; \
    rm -rf "/tmp/dlib-${DLIB_VERSION}"

# Clone, build, and configure OpenFace
WORKDIR /app
RUN set -eux; \
    git clone --branch "${OPENFACE_REF}" --depth 1 --recursive https://github.com/TadasBaltrusaitis/OpenFace.git "${OPENFACE_DIR}"; \
    cd "${OPENFACE_DIR}"; \
    bash ./download_models.sh; \
    mkdir -p build; \
    cd build; \
    cmake .. \
      -DCMAKE_BUILD_TYPE=Release \
      -DOpenCV_DIR=/opt/opencv-4.8.1/lib/cmake/opencv4; \
    make -j"$(nproc)"; \
    make install; \
    ldconfig; \
    mkdir -p "${OPENFACE_CONFIG_DIR}/classifiers" "${OPENFACE_DIR}/classifiers"; \
    cp /opt/opencv-4.8.1/share/opencv4/haarcascades/haarcascade_frontalface_alt.xml "${OPENFACE_CONFIG_DIR}/classifiers/"; \
    ln -sf "${OPENFACE_CONFIG_DIR}/classifiers/haarcascade_frontalface_alt.xml" "${OPENFACE_DIR}/classifiers/haarcascade_frontalface_alt.xml"; \
    rm -rf "${OPENFACE_DIR}/.git"

# --------------------------------------------------------------
# Install TalkNet-ASD
# --------------------------------------------------------------
WORKDIR /app
RUN git clone https://github.com/TaoRuijie/TalkNet-ASD.git /app/TalkNet-ASD

RUN /envs/env_3di/bin/pip install --no-cache-dir \
    torchaudio==2.1.0 \
    --extra-index-url https://download.pytorch.org/whl/cu121

RUN /envs/env_3di/bin/pip install --no-cache-dir \
    tqdm \
    python_speech_features \
    gdown \
    youtube-dl \
    ffmpeg-python \
    numpy==1.24.4 \
    click \
    platformdirs && \
    /envs/env_3di/bin/pip install --no-cache-dir --no-deps scenedetect==0.5.6.1

# Patch numpy deprecation and globally suppress numpy subnormal warnings
RUN sed -i 's/np\.int/int/g' /app/TalkNet-ASD/model/faceDetector/s3fd/box_utils.py
ENV PYTHONWARNINGS="ignore:The value of the smallest subnormal for:UserWarning"

# Download Pretrained Models for TalkNet-ASD
WORKDIR /app/TalkNet-ASD
RUN /envs/env_3di/bin/gdown 1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea -O /app/TalkNet-ASD/pretrain_TalkSet.model && \
    /envs/env_3di/bin/gdown 1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt -O /app/TalkNet-ASD/model/faceDetector/s3fd/sfd_face.pth

# --------------------------------------------------------------
# Install SAM-3D-Body (Isolated Python 3.11 Environment with CUDA 12.2)
# --------------------------------------------------------------
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa -y && \
    apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3.11-venv && \
    rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /envs/env_sam3dbody && \
    /envs/env_sam3dbody/bin/pip install --no-cache-dir --upgrade pip wheel "setuptools<82" ninja

# Setup Environment Activation Variables for CUDA 12.2
RUN echo 'export CUDA_HOME=/usr/local/cuda-12.2' >> /envs/env_sam3dbody/bin/activate && \
    echo 'export PATH=/usr/local/cuda-12.2/bin:$PATH' >> /envs/env_sam3dbody/bin/activate && \
    echo 'export LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH' >> /envs/env_sam3dbody/bin/activate && \
    echo 'export PKG_CONFIG_PATH=/opt/opencv-4.8.1/lib/pkgconfig:$PKG_CONFIG_PATH' >> /envs/env_sam3dbody/bin/activate && \
    echo 'export OpenCV_DIR=/opt/opencv-4.8.1/lib/cmake/opencv4' >> /envs/env_sam3dbody/bin/activate

RUN export CUDA_HOME=/usr/local/cuda-12.2 && \
    export PATH=/usr/local/cuda-12.2/bin:$PATH && \
    export LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH && \
    export PKG_CONFIG_PATH=/opt/opencv-4.8.1/lib/pkgconfig:$PKG_CONFIG_PATH && \
    export OpenCV_DIR=/opt/opencv-4.8.1/lib/cmake/opencv4 && \
    # Install PyTorch 
    /envs/env_sam3dbody/bin/pip install --no-cache-dir \
        torch torchvision \
        --index-url https://download.pytorch.org/whl/cu121 && \
    # Install dependencies for SAM-3D-Body
    /envs/env_sam3dbody/bin/pip install pytorch-lightning pyrender \
    yacs scikit-image einops timm dill pandas rich hydra-core hydra-submitit-launcher \
    hydra-colorlog pyrootutils webdataset chump networkx==3.2.1 roma joblib seaborn \
    wandb appdirs appnope ffmpeg cython jsonlines pytest xtcocotools loguru optree \
    fvcore black pycocotools tensorboard && \
    # Install Detectron2 (specific commit) for SAM-3D-Body
    /envs/env_sam3dbody/bin/pip install --no-build-isolation --no-deps \
        'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' && \
    # Install MoGe
    /envs/env_sam3dbody/bin/pip install git+https://github.com/microsoft/MoGe.git && \
    # Install SAM3 (minimal installation of sam3 only to support its inference)
    cd /tmp && \
    git clone https://github.com/facebookresearch/sam3.git && \
    cd sam3 && \
    /envs/env_sam3dbody/bin/pip install -e . && \
    /envs/env_sam3dbody/bin/pip install decord psutil && \
    cd /app && rm -rf /tmp/sam3 && \
    # Install SAM-3D-Body
    git clone https://github.com/facebookresearch/sam-3d-body.git /app/SAM-3D-Body

# Route Detectron2 (FVCore) and PyTorch caches to the persistent host mount
ENV FVCORE_CACHE=/app/models/sam_models/fvcore_cache
ENV TORCH_HOME=/app/models/sam_models/torch_cache
ENV HF_HOME=/app/models/sam_models/hf_cache

# --------------------------------------------------------------
# Workspace & Execution Setup
# --------------------------------------------------------------
WORKDIR /app

# Add entrypoint script
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]





# # --------------------------------------------------------------
# # 10. Install SAM-Body4D (Isolated Python 3.12 Environment with CUDA 11.8)
# # --------------------------------------------------------------
# RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common && \
#     add-apt-repository ppa:deadsnakes/ppa -y && \
#     apt-get update && apt-get install -y --no-install-recommends \
#     python3.12 python3.12-dev python3.12-venv && \
#     rm -rf /var/lib/apt/lists/*

# WORKDIR /envs
# RUN python3.12 -m venv /envs/env_sambody && \
#     /envs/env_sambody/bin/pip install --no-cache-dir --upgrade pip wheel "setuptools<82" ninja

# # Setup Environment Activation Variables for CUDA 11.8
# RUN echo 'export CUDA_HOME=/usr/local/cuda-11.8' >> /envs/env_sambody/bin/activate && \
#     echo 'export PATH=/usr/local/cuda-11.8/bin:$PATH' >> /envs/env_sambody/bin/activate && \
#     echo 'export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH' >> /envs/env_sambody/bin/activate

# WORKDIR /app
# RUN git clone https://github.com/gaomingqi/sam-body4d.git /app/SAM-Body4D

# WORKDIR /app/SAM-Body4D
# RUN export CUDA_HOME=/usr/local/cuda-11.8 && \
#     export PATH=/usr/local/cuda-11.8/bin:$PATH && \
#     export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH && \
#     # Install PyTorch 
#     /envs/env_sambody/bin/pip install --no-cache-dir \
#         torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
#         --index-url https://download.pytorch.org/whl/cu118 && \
#     # Install Detectron2 
#     /envs/env_sambody/bin/pip install --no-cache-dir \
#         'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' \
#         --no-build-isolation --no-deps && \
#     # Patch the conflicting NumPy requirement in sam3 to prevent resolution failures
#     # sed -i 's/numpy==1.26/numpy/g' models/sam3/pyproject.toml && \
#     # Install sam3 and body4d
#     /envs/env_sambody/bin/pip install --no-cache-dir -e models/sam3 && \
#     /envs/env_sambody/bin/pip install --no-cache-dir -e .
#     # /envs/env_sambody/bin/pip install --no-cache-dir \
#     #     --extra-index-url https://download.pytorch.org/whl/cu118 \
#     #     -e models/sam3 && \
#     # /envs/env_sambody/bin/pip install --no-cache-dir \
#     #     --extra-index-url https://download.pytorch.org/whl/cu118 \
#     #     -e .

# # Route Detectron2/iopath cache to the persistent host mount
# ENV FVCORE_CACHE=/app/models/fvcore_cache