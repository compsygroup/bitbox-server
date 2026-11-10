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

echo "--- Downloading OpenFace Patch Experts ---"
OF_PATCH_DIR="$MOUNT_DIR/openface_models"
mkdir -p "$OF_PATCH_DIR"

wget -c -O "$OF_PATCH_DIR/cen_patches_0.25_of.dat" https://huggingface.co/DmitrMakeev/one-shot-talking-face/resolve/main/OpenFace/model/patch_experts/cen_patches_0.25_of.dat
wget -c -O "$OF_PATCH_DIR/cen_patches_0.35_of.dat" https://huggingface.co/DmitrMakeev/one-shot-talking-face/resolve/main/OpenFace/model/patch_experts/cen_patches_0.35_of.dat
wget -c -O "$OF_PATCH_DIR/cen_patches_0.50_of.dat" https://huggingface.co/DmitrMakeev/one-shot-talking-face/resolve/main/OpenFace/model/patch_experts/cen_patches_0.50_of.dat
wget -c -O "$OF_PATCH_DIR/cen_patches_1.00_of.dat" https://huggingface.co/DmitrMakeev/one-shot-talking-face/resolve/main/OpenFace/model/patch_experts/cen_patches_1.00_of.dat

echo "--- Downloading SAM-3D-Body Models ---"
hf download facebook/sam3 sam3.pt --local-dir "$MOUNT_DIR/sam_models/sam3"
hf download facebook/sam-3d-body-dinov3 model.ckpt model_config.yaml assets/mhr_model.pt --local-dir "$MOUNT_DIR/sam_models/sam-3d-body-dinov3"
hf download Ruicheng/moge-2-vitl-normal model.pt

echo "--- Downloading Detectron2 & DINOv3 into Shared Caches ---"
FVCORE_PATH="$FVCORE_CACHE/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692"
mkdir -p "$FVCORE_PATH"
hf download hngan/ViTDet_COCO model_final_f05665.pkl --local-dir "$FVCORE_PATH"

TORCH_HUB_PATH="$TORCH_HOME/hub"
mkdir -p "$TORCH_HUB_PATH/checkpoints"
curl -L -k https://github.com/facebookresearch/dinov3/zipball/main -o "$TORCH_HUB_PATH/main.zip"
unzip -q "$TORCH_HUB_PATH/main.zip" -d "$TORCH_HUB_PATH"
rm -rf "$TORCH_HUB_PATH/facebookresearch_dinov3_main"
mv "$TORCH_HUB_PATH"/facebookresearch-dinov3-* "$TORCH_HUB_PATH/facebookresearch_dinov3_main"
rm "$TORCH_HUB_PATH/main.zip"
touch "$TORCH_HUB_PATH/trusted_list"

echo "--- Downloading FacialBasis Weights ---"
wget --no-check-certificate https://raw.githubusercontent.com/Juyong/3DFace/master/Exp_Pca.bin -O "$MOUNT_DIR/facial_basis/Exp_Pca.bin"
wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/backbone.pth -O "$MOUNT_DIR/facial_basis/backbone.pth"
wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth -O "$MOUNT_DIR/facial_basis/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth"
wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/sep_modelv3SP15.00combined_celeb_ytfacesresnet501e-052True139979_V2.pth -O "$MOUNT_DIR/facial_basis/sep_modelv3SP15.00combined_celeb_ytfacesresnet501e-052True139979_V2.pth"
wget --no-check-certificate https://sariyanidi.com/dbox/3DIlite/resnet50-0676ba61.pth -O "$MOUNT_DIR/facial_basis/resnet50-0676ba61.pth"

echo "--- Downloading TalkNet-ASD Weights ---"
gdown 1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea -O "$MOUNT_DIR/talknet/pretrain_TalkSet.model"
gdown 1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt -O "$MOUNT_DIR/talknet/sfd_face.pth"

echo "--- Downloading TRACE Weights ---"
wget --no-check-certificate https://github.com/YapaLab/yolo-face/releases/download/1.0.0/yolov8n-face.pt -O "$MOUNT_DIR/trace/yolov8n-face.pt"
gdown 1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI -O "$MOUNT_DIR/trace/adaface_ir50_ms1mv2.ckpt"
curl -L -k "https://download.pytorch.org/models/resnet18-f37072fd.pth" -o "$TORCH_HUB_PATH/checkpoints/resnet18-f37072fd.pth"
curl -L -k "https://github.com/DefTruth/torchlm/releases/download/torchlm-0.1.6-alpha/pipnet_resnet18_10x68x32x256_300w.pth" -o "$TORCH_HUB_PATH/checkpoints/pipnet_resnet18_10x68x32x256_300w.pth"

echo "All models successfully downloaded into $MOUNT_DIR"