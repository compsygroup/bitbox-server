FROM nvidia/cuda:12.2.2-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# Copy corporate root CA certificate into the system trust store
COPY certadmin_netskope.pem /usr/local/share/ca-certificates/certadmin_netskope.crt
RUN chmod 644 /usr/local/share/ca-certificates/certadmin_netskope.crt && update-ca-certificates

ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    PYTHONWARNINGS="ignore:The value of the smallest subnormal for:UserWarning" \
    FVCORE_CACHE=/app/models/cache/fvcore_cache \
    TORCH_HOME=/app/models/cache/torch_home \
    HF_HOME=/app/models/cache/hf_cache

# --------------------------------------------------------------
# System Dependencies & Build Tools (Unified on Native Python 3.10)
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
# Create Single Unified Virtual Environment (BitBox)
# --------------------------------------------------------------
WORKDIR /envs
RUN python3 -m venv /envs/bitbox && \
    /envs/bitbox/bin/pip install --no-cache-dir --upgrade pip wheel "setuptools<82" ninja

# Setup Environment Activation Variables
RUN echo 'export CUDA_HOME=/usr/local/cuda-12.2' >> /envs/bitbox/bin/activate && \
    echo 'export PATH=/usr/local/cuda-12.2/bin:$PATH' >> /envs/bitbox/bin/activate && \
    echo 'export LD_LIBRARY_PATH=/envs/bitbox/lib/python3.10/site-packages/nvidia/cublas/lib:/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH' >> /envs/bitbox/bin/activate && \
    echo 'export PKG_CONFIG_PATH=/opt/opencv-4.8.1/lib/pkgconfig:$PKG_CONFIG_PATH' >> /envs/bitbox/bin/activate && \
    echo 'export OpenCV_DIR=/opt/opencv-4.8.1/lib/cmake/opencv4' >> /envs/bitbox/bin/activate

# Install PyTorch Stack First
RUN /envs/bitbox/bin/pip install --no-cache-dir \
    torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --extra-index-url https://download.pytorch.org/whl/cu121

# Install All Core & 3rd Party Python Dependencies
RUN /envs/bitbox/bin/pip install --no-cache-dir \
    torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    fastapi[standard] uvicorn scikit-learn==1.3.2 matplotlib==3.7.5 scipy==1.10.1 \
    numpy==1.24.4 kornia==0.7.3 scikit-image==0.21.0 pandas==2.0.3 \
    certifi==2024.7.4 charset-normalizer==3.3.2 clarabel==0.7.1 cvxpy==1.5.2 ecos==2.0.13 \
    fonttools==4.50.0 fsspec==2025.2.0 idna==3.7 importlib-resources==6.4.0 jinja2==3.1.4 \
    joblib==1.3.2 kiwisolver==1.4.5 \
    osqp==0.6.5 packaging==24.0 pillow==10.3.0 pyparsing==3.1.2 pytz==2024.1 qdldl==0.1.7.post0 \
    scs==3.2.4.post1 six==1.16.0 threadpoolctl==3.4.0 tzdata==2024.1 urllib3==2.2.2 zipp==3.18.1 \
    tqdm python_speech_features gdown youtube-dl ffmpeg-python click platformdirs \
    pytorch-lightning pyrender yacs einops timm dill rich hydra-core hydra-submitit-launcher \
    hydra-colorlog pyrootutils webdataset chump networkx==3.2.1 roma seaborn wandb appdirs \
    appnope cython jsonlines pytest xtcocotools loguru optree fvcore black pycocotools tensorboard && \
    /envs/bitbox/bin/pip install --no-cache-dir --no-deps scenedetect==0.5.6.1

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
      -D WITH_CUDA=ON -D WITH_CUDNN=ON -D OPENCV_DNN_CUDA=ON -D WITH_CUBLAS=ON \
      -D CUDA_FAST_MATH=ON -D ENABLE_FAST_MATH=ON -D BUILD_opencv_cudacodec=OFF \
      -D OPENCV_EXTRA_MODULES_PATH=../opencv_contrib/modules \
      -D OPENCV_ENABLE_NONFREE=ON -D WITH_TBB=ON -D WITH_V4L=ON -D WITH_QT=OFF \
      -D WITH_FFMPEG=ON -D WITH_OPENGL=ON -D WITH_GSTREAMER=ON \
      -D BUILD_JPEG=ON -D BUILD_WEBP=ON -D BUILD_PNG=ON -D BUILD_TIFF=ON \
      -D OPENCV_GENERATE_PKGCONFIG=ON -D OPENCV_PC_FILE_NAME=opencv4.pc \
      -D CMAKE_CXX_STANDARD=14 -D BUILD_EXAMPLES=OFF -D INSTALL_PYTHON_EXAMPLES=OFF -D INSTALL_C_EXAMPLES=OFF \
      -D PYTHON3_EXECUTABLE=/envs/bitbox/bin/python \
      -D OPENCV_PYTHON3_INSTALL_PATH=/envs/bitbox/lib/python3.10/site-packages ../opencv && \
    make -j$(nproc) && make install && ldconfig && \
    mkdir -p /envs/bitbox/lib/python3.10/site-packages/opencv_python-4.8.1.dist-info && \
    printf "Metadata-Version: 2.1\nName: opencv-python\nVersion: 4.8.1\n" > /envs/bitbox/lib/python3.10/site-packages/opencv_python-4.8.1.dist-info/METADATA && \
    mkdir -p /envs/bitbox/lib/python3.10/site-packages/opencv_python_headless-4.8.1.dist-info && \
    printf "Metadata-Version: 2.1\nName: opencv-python-headless\nVersion: 4.8.1\n" > /envs/bitbox/lib/python3.10/site-packages/opencv_python_headless-4.8.1.dist-info/METADATA && \
    cd / && rm -rf /tmp/opencv_build

# --------------------------------------------------------------
# Install Detectron2, MoGe, and SAM3 
# (Must happen AFTER OpenCV mocks are created)
# --------------------------------------------------------------
WORKDIR /app
RUN export CUDA_HOME=/usr/local/cuda-12.2 PATH=/usr/local/cuda-12.2/bin:$PATH \
           LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH && \
    /envs/bitbox/bin/pip freeze | grep -v '@' > /tmp/constraints.txt && \
    /envs/bitbox/bin/pip install -c /tmp/constraints.txt --no-build-isolation --no-deps 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' && \
    /envs/bitbox/bin/pip install -c /tmp/constraints.txt --no-deps git+https://github.com/microsoft/MoGe.git && \
    cd /tmp && git clone https://github.com/facebookresearch/sam3.git && cd sam3 && \
    /envs/bitbox/bin/pip install -c /tmp/constraints.txt --no-deps . decord psutil && cd /app && rm -rf /tmp/sam3

# --------------------------------------------------------------
# Install 3DI
# --------------------------------------------------------------
WORKDIR /app
RUN git clone --branch bitbox_v1.1 https://github.com/compsygroup/3DI.git /app_3di_tmp && \
    ln -sfn /usr/local/cuda-12.2 /usr/local/cuda && \
    export CUDACXX=/usr/local/cuda-12.2/bin/nvcc CUDA_HOME=/usr/local/cuda-12.2 \
           PATH=/usr/local/cuda-12.2/bin:$PATH \
           LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH \
           PKG_CONFIG_PATH=/opt/opencv-4.8.1/lib/pkgconfig:$PKG_CONFIG_PATH \
           OpenCV_DIR=/opt/opencv-4.8.1/lib/cmake/opencv4 && \
    cd /app_3di_tmp/build && chmod +x builder.sh && ./builder.sh && \
    cd /app_3di_tmp/build && chmod +x *.py && \
    cd /app_3di_tmp/build/scripts && chmod +x *.py && \
    mv /app_3di_tmp/build /app/3DI && \
    rm -rf /app_3di_tmp
RUN curl -fsSL https://raw.githubusercontent.com/compsygroup/bitbox-server/refs/heads/main/scripts/process_3di.py -o /app/3DI/process_3di.py && chmod +x /app/3DI/process_3di.py && \
    curl -fsSL https://raw.githubusercontent.com/compsygroup/bitbox-server/refs/heads/main/scripts/process_3di_single_person.py -o /app/3DI/process_3di_single_person.py && chmod +x /app/3DI/process_3di_single_person.py

# --------------------------------------------------------------
# Install FacialBasis
# --------------------------------------------------------------
RUN git clone https://github.com/NVlabs/nvdiffrast /tmp/nvdiffrast && \
    export CUDA_HOME=/usr/local/cuda-12.2 CUDACXX=/usr/local/cuda-12.2/bin/nvcc \
           PATH=/usr/local/cuda-12.2/bin:$PATH PKG_CONFIG_PATH=/usr/local/cuda-12.2/lib/pkgconfig:$PKG_CONFIG_PATH \
           LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH \
           TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX" && \
    /envs/bitbox/bin/pip freeze | grep -v '@' > /tmp/constraints.txt && \
    /envs/bitbox/bin/pip install -c /tmp/constraints.txt --no-cache-dir --no-build-isolation /tmp/nvdiffrast && \
    rm -rf /tmp/nvdiffrast

RUN git clone https://github.com/sariyanidi/FacialBasis /app/FacialBasis && \
    chmod +x /app/FacialBasis/process_video.py /app/FacialBasis/compute_local_exp_coefficients.py && \
    sed -i -e '8i import warnings' -e '8i warnings.filterwarnings("ignore", ".*smallest subnormal.*", category=UserWarning, module="numpy.core.getlimits")' /app/FacialBasis/process_video.py

WORKDIR /app/3DI/models
RUN tar -xvzf lmodels.tar.gz && rm -f lmodels.tar.gz && \
    mkdir -p /app/3DI/models/raw /app/FacialBasis/data/raw

RUN git clone --depth 1 https://github.com/deepinsight/insightface.git /tmp/insightface && \
    mkdir -p /app/FacialBasis/models/checkpoints /app/FacialBasis/checkpoints && \
    cp -r /tmp/insightface/recognition/arcface_torch /app/FacialBasis/models/ && \
    rm -rf /tmp/insightface

WORKDIR /app/FacialBasis
RUN cp /app/3DI/video_detect_* . && cp /app/3DI/video_undistort . && cp -r /app/3DI/configs . && \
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

WORKDIR /app/FacialBasis
RUN git clone https://github.com/sariyanidi/face_alignment_opencv.git && \
    mv face_alignment_opencv /app/FacialBasis/face_alignment && \
    chmod +x /app/FacialBasis/face_alignment/*.py && \
    sed -i 's|parser.add_argument("video_path".*|&\nparser.add_argument("output_path", type=str, help="Path for output files")|' /app/FacialBasis/face_alignment/process_video.py && \
    sed -i 's|csv_path = .*|csv_path = os.path.join(args.output_path, os.path.splitext(os.path.basename(args.video_path))[0] + ".landmarks")|' /app/FacialBasis/face_alignment/process_video.py

# --------------------------------------------------------------
# Install Openface
# --------------------------------------------------------------
ENV OPENFACE_DIR=/app/OpenFace \
    OPENFACE_CONFIG_DIR=/usr/local/etc/OpenFace \
    PATH=/app/OpenFace/build/bin:${PATH}
ARG DLIB_VERSION=19.24.6
ARG OPENFACE_REF=OpenFace_2.2.0

RUN set -eux; \
    cd /tmp; wget -q "https://github.com/davisking/dlib/archive/refs/tags/v${DLIB_VERSION}.tar.gz" -O dlib.tar.gz; \
    tar -xzf dlib.tar.gz; rm dlib.tar.gz; \
    mkdir -p "dlib-${DLIB_VERSION}/build"; cd "dlib-${DLIB_VERSION}/build"; \
    cmake .. -DCMAKE_BUILD_TYPE=Release -DDLIB_USE_CUDA=OFF; \
    make -j"$(nproc)"; make install; ldconfig; \
    rm -rf "/tmp/dlib-${DLIB_VERSION}"

WORKDIR /app
RUN set -eux; \
    git clone --branch "${OPENFACE_REF}" --depth 1 --recursive https://github.com/TadasBaltrusaitis/OpenFace.git "${OPENFACE_DIR}"; \
    cd "${OPENFACE_DIR}";\
    mkdir -p build; cd build; \
    cmake .. -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=/opt/opencv-4.8.1/lib/cmake/opencv4; \
    make -j"$(nproc)"; make install; ldconfig; \
    mkdir -p "${OPENFACE_CONFIG_DIR}/classifiers" "${OPENFACE_DIR}/classifiers"; \
    cp /opt/opencv-4.8.1/share/opencv4/haarcascades/haarcascade_frontalface_alt.xml "${OPENFACE_CONFIG_DIR}/classifiers/"; \
    ln -sf "${OPENFACE_CONFIG_DIR}/classifiers/haarcascade_frontalface_alt.xml" "${OPENFACE_DIR}/classifiers/haarcascade_frontalface_alt.xml"; \
    rm -rf "${OPENFACE_DIR}/.git"

# --------------------------------------------------------------
# Install TalkNet-ASD
# --------------------------------------------------------------
WORKDIR /app
RUN git clone https://github.com/TaoRuijie/TalkNet-ASD.git /app/TalkNet-ASD && \
    sed -i 's/np\.int/int/g' /app/TalkNet-ASD/model/faceDetector/s3fd/box_utils.py && \
    sed -i 's/visualization(vidTracks, scores, args)/pass/g' /app/TalkNet-ASD/demoTalkNet.py && \
    sed -i "s/cropFile + 't.avi'/cropFile + '.avi'/g" /app/TalkNet-ASD/demoTalkNet.py && \
    sed -i '/-c:v copy -c:a copy %s\.avi/,+3d' /app/TalkNet-ASD/demoTalkNet.py && \
    sed -i "/sys.stderr.write('%s-%05d/d" /app/TalkNet-ASD/demoTalkNet.py

# --------------------------------------------------------------
# Install SAM-3D-Body 
# --------------------------------------------------------------
WORKDIR /app
RUN /envs/bitbox/bin/pip freeze | grep -v '@' > /tmp/constraints.txt && \
    /envs/bitbox/bin/pip install -c /tmp/constraints.txt "https://github.com/EasternJournalist/utils3d-moge/archive/62f09d58509485564e24d5d9f6aac9ee9ebc0c37.zip" && \
    git clone https://github.com/facebookresearch/sam-3d-body.git /app/SAM-3D-Body && \
    curl -fsSL https://raw.githubusercontent.com/compsygroup/bitbox-server/refs/heads/main/scripts/process_sam3dbody.py -o /app/SAM-3D-Body/process_sam3dbody.py && chmod +x /app/SAM-3D-Body/process_sam3dbody.py

# --------------------------------------------------------------
# Install TRACE
# --------------------------------------------------------------
WORKDIR /app
RUN git clone https://github.com/compsygroup/trace.git /app/Trace && \
    cd /app/Trace && \
    /bin/bash -c "source /envs/bitbox/bin/activate && pip freeze | grep -v '^\-e' | grep -v '@' > /tmp/constraints.txt && pip install -c /tmp/constraints.txt -r requirements.txt && chmod +x setup.sh && ./setup.sh" && \
    sed -i '1i import torch' facetrace/__init__.py && \
    sed -i 's/from collections import Mapping, OrderedDict/from collections.abc import Mapping\nfrom collections import OrderedDict/g' third_party/BoT-SORT/fast_reid/fastreid/evaluation/testing.py && \
    find third_party/BoT-SORT/fast_reid/ -name "*.py" -exec sed -i 's/from collections import Mapping/from collections.abc import Mapping/g' {} + && \
    find third_party/BoT-SORT/fast_reid/ -name "*.py" -exec sed -i 's/from torch._six import.*/string_classes = str; int_classes = int/g' {} +

# --------------------------------------------------------------
# Install API Server Dependencies
# --------------------------------------------------------------
RUN /envs/bitbox/bin/pip freeze | grep -v '@' > /tmp/constraints.txt && \
    /envs/bitbox/bin/pip install -c /tmp/constraints.txt pyarrow

# --------------------------------------------------------------
# Workspace & Execution Setup
# --------------------------------------------------------------
WORKDIR /app
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]