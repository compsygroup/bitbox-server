#!/bin/bash
set -e

# Base directory matching the Docker volume mount
MOUNT_DIR="./models"
CACHE_DIR="$MOUNT_DIR/cache"

# Define Cache Paths (Shared across multiple apps like TRACE, SAM, etc.)
export HF_HOME="$CACHE_DIR/hf_cache"
export TORCH_HOME="$CACHE_DIR/torch_home"
export FVCORE_CACHE="$CACHE_DIR/fvcore_cache"

mkdir -p "$HF_HOME" "$TORCH_HOME" "$FVCORE_CACHE"
mkdir -p "$MOUNT_DIR/sam_models" "$MOUNT_DIR/facial_basis" "$MOUNT_DIR/talknet" "$MOUNT_DIR/trace"

export HF_HUB_DISABLE_SSL_VERIFY=1
export PYTHONHTTPSVERIFY=0
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export CURL_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt
export PIP_CERT=/etc/pki/tls/certs/ca-bundle.crt

# Require gdown for GDrive downloads
if ! command -v gdown &> /dev/null; then
    echo "gdown is required but not installed. Please install it using: pip install gdown"
    exit 1
fi

hf auth login

# ==================================================
echo "--- Downloading OpenFace Patch Experts ---"
# ==================================================
OF_PATCH_DIR="$MOUNT_DIR/openface_models"
mkdir -p "$OF_PATCH_DIR"

if [ ! -f "$OF_PATCH_DIR/cen_patches_0.25_of.dat" ]; then
    wget -c -O "$OF_PATCH_DIR/cen_patches_0.25_of.dat" https://huggingface.co/DmitrMakeev/one-shot-talking-face/resolve/main/OpenFace/model/patch_experts/cen_patches_0.25_of.dat
fi
if [ ! -f "$OF_PATCH_DIR/cen_patches_0.35_of.dat" ]; then
    wget -c -O "$OF_PATCH_DIR/cen_patches_0.35_of.dat" https://huggingface.co/DmitrMakeev/one-shot-talking-face/resolve/main/OpenFace/model/patch_experts/cen_patches_0.35_of.dat
fi
if [ ! -f "$OF_PATCH_DIR/cen_patches_0.50_of.dat" ]; then
    wget -c -O "$OF_PATCH_DIR/cen_patches_0.50_of.dat" https://huggingface.co/DmitrMakeev/one-shot-talking-face/resolve/main/OpenFace/model/patch_experts/cen_patches_0.50_of.dat
fi
if [ ! -f "$OF_PATCH_DIR/cen_patches_1.00_of.dat" ]; then
    wget -c -O "$OF_PATCH_DIR/cen_patches_1.00_of.dat" https://huggingface.co/DmitrMakeev/one-shot-talking-face/resolve/main/OpenFace/model/patch_experts/cen_patches_1.00_of.dat
fi

# ==================================================
echo "--- Downloading SAM-3D-Body Models ---"
# ==================================================
if [ ! -f "$MOUNT_DIR/sam_models/sam3/sam3.pt" ]; then
    hf download facebook/sam3 sam3.pt --local-dir "$MOUNT_DIR/sam_models/sam3"
fi
if [ ! -f "$MOUNT_DIR/sam_models/sam-3d-body-dinov3/model.ckpt" ]; then
    hf download facebook/sam-3d-body-dinov3 model.ckpt model_config.yaml assets/mhr_model.pt --local-dir "$MOUNT_DIR/sam_models/sam-3d-body-dinov3"
fi
if [ ! -f "$MOUNT_DIR/sam_models/moge-2-vitl-normal/model.pt" ]; then
    hf download microsoft/moge-2-vitl-normal model.pt --local-dir "$MOUNT_DIR/sam_models/moge-2-vitl-normal"
fi

# ==================================================
echo "--- Downloading Detectron2 & DINOv3 into Shared Caches ---"
# ==================================================
FVCORE_PATH="$FVCORE_CACHE/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692"
mkdir -p "$FVCORE_PATH"
if [ ! -f "$FVCORE_PATH/model_final_f05665.pkl" ]; then
    hf download hngan/ViTDet_COCO model_final_f05665.pkl --local-dir "$FVCORE_PATH"
fi

TORCH_HUB_PATH="$TORCH_HOME/hub"
mkdir -p "$TORCH_HUB_PATH/checkpoints"
if [ ! -d "$TORCH_HUB_PATH/facebookresearch_dinov3_main" ]; then
    curl -L -k https://github.com/facebookresearch/dinov3/zipball/main -o "$TORCH_HUB_PATH/main.zip"
    unzip -q "$TORCH_HUB_PATH/main.zip" -d "$TORCH_HUB_PATH"
    rm -rf "$TORCH_HUB_PATH/facebookresearch_dinov3_main"
    mv "$TORCH_HUB_PATH"/facebookresearch-dinov3-* "$TORCH_HUB_PATH/facebookresearch_dinov3_main"
    rm "$TORCH_HUB_PATH/main.zip"
    touch "$TORCH_HUB_PATH/trusted_list"
fi

# ==================================================
echo "--- Downloading FacialBasis Weights ---"
# ==================================================
if [ ! -f "$MOUNT_DIR/facial_basis/Exp_Pca.bin" ]; then
    wget --no-check-certificate https://raw.githubusercontent.com/Juyong/3DFace/master/Exp_Pca.bin -O "$MOUNT_DIR/facial_basis/Exp_Pca.bin"
fi
if [ ! -f "$MOUNT_DIR/facial_basis/backbone.pth" ]; then
    wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/backbone.pth -O "$MOUNT_DIR/facial_basis/backbone.pth"
fi
if [ ! -f "$MOUNT_DIR/facial_basis/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth" ]; then
    wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth -O "$MOUNT_DIR/facial_basis/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth"
fi
if [ ! -f "$MOUNT_DIR/facial_basis/sep_modelv3SP15.00combined_celeb_ytfacesresnet501e-052True139979_V2.pth" ]; then
    wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/sep_modelv3SP15.00combined_celeb_ytfacesresnet501e-052True139979_V2.pth -O "$MOUNT_DIR/facial_basis/sep_modelv3SP15.00combined_celeb_ytfacesresnet501e-052True139979_V2.pth"
fi
if [ ! -f "$MOUNT_DIR/facial_basis/resnet50-0676ba61.pth" ]; then
    wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/resnet50-0676ba61.pth -O "$MOUNT_DIR/facial_basis/resnet50-0676ba61.pth"
fi
if [ ! -f "$MOUNT_DIR/facial_basis/deploy.prototxt" ]; then
    wget --no-check-certificate http://www.sariyanidi.com/dbox/deploy.prototxt -O "$MOUNT_DIR/facial_basis/deploy.prototxt"
fi
if [ ! -f "$MOUNT_DIR/facial_basis/res10_300x300_ssd_iter_140000_fp16.caffemodel" ]; then
    wget --no-check-certificate http://www.sariyanidi.com/dbox/res10_300x300_ssd_iter_140000_fp16.caffemodel -O "$MOUNT_DIR/facial_basis/res10_300x300_ssd_iter_140000_fp16.caffemodel"
fi
if [ ! -f "$MOUNT_DIR/facial_basis/model_FAN_frozen.pb" ]; then
    wget --no-check-certificate http://www.sariyanidi.com/dbox/model_FAN_frozen.pb -O "$MOUNT_DIR/facial_basis/model_FAN_frozen.pb"
fi

# ==================================================
echo "--- Downloading TalkNet-ASD Weights ---"
# ==================================================
if [ ! -f "$MOUNT_DIR/talknet/pretrain_TalkSet.model" ]; then
    gdown 1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea -O "$MOUNT_DIR/talknet/pretrain_TalkSet.model"
fi
if [ ! -f "$MOUNT_DIR/talknet/sfd_face.pth" ]; then
    gdown 1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt -O "$MOUNT_DIR/talknet/sfd_face.pth"
fi

# ==================================================
echo "--- Downloading TRACE Weights ---"
# ==================================================
if [ ! -f "$MOUNT_DIR/trace/yolov8n-face.pt" ]; then
    wget --no-check-certificate https://github.com/YapaLab/yolo-face/releases/download/1.0.0/yolov8n-face.pt -O "$MOUNT_DIR/trace/yolov8n-face.pt"
fi
if [ ! -f "$MOUNT_DIR/trace/adaface_ir50_ms1mv2.ckpt" ]; then
    gdown 1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI -O "$MOUNT_DIR/trace/adaface_ir50_ms1mv2.ckpt"
fi
if [ ! -f "$TORCH_HUB_PATH/checkpoints/resnet18-f37072fd.pth" ]; then
    curl -L -k "https://download.pytorch.org/models/resnet18-f37072fd.pth" -o "$TORCH_HUB_PATH/checkpoints/resnet18-f37072fd.pth"
fi
if [ ! -f "$TORCH_HUB_PATH/checkpoints/pipnet_resnet18_10x68x32x256_300w.pth" ]; then
    curl -L -k "https://github.com/DefTruth/torchlm/releases/download/torchlm-0.1.6-alpha/pipnet_resnet18_10x68x32x256_300w.pth" -o "$TORCH_HUB_PATH/checkpoints/pipnet_resnet18_10x68x32x256_300w.pth"
fi

# ==================================================
echo "All models successfully downloaded into $MOUNT_DIR"
# ==================================================
