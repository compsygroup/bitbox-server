#!/bin/bash
set -e

# Define your local destination directory
TARGET_DIR="models/sam_models"
mkdir -p "$TARGET_DIR"

export HF_HOME="$TARGET_DIR/hf_cache"

# sudo cp certadmin_netskope.pem /etc/pki/ca-trust/source/anchors/certadmin_netskope.pem
# sudo chmod 644 /etc/pki/ca-trust/source/anchors/certadmin_netskope.pem
# sudo update-ca-trust
export HF_HUB_DISABLE_SSL_VERIFY=1
export PYTHONHTTPSVERIFY=0
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export CURL_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt
export PIP_CERT=/etc/pki/tls/certs/ca-bundle.crt

hf auth login

# SAM3 (Gated - Requires Hugging Face Access Approval)
hf download facebook/sam3 sam3.pt \
  --local-dir "$TARGET_DIR/sam3"

# SAM-3D-Body (Gated - Requires Hugging Face Access Approval)
hf download facebook/sam-3d-body-dinov3 model.ckpt model_config.yaml assets/mhr_model.pt \
  --local-dir "$TARGET_DIR/sam-3d-body-dinov3"

# Detectron2 ViTDet (model_final_f05665.pkl)
# We replicate the FVCORE_CACHE directory structure so Detectron2 finds it instantly
FVCORE_PATH="$TARGET_DIR/fvcore_cache/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692"
mkdir -p "$FVCORE_PATH"
hf download hngan/ViTDet_COCO model_final_f05665.pkl --local-dir "$FVCORE_PATH"

# Torch Hub DINOv3 (main.zip)
# We replicate the TORCH_HOME directory structure so Torch Hub finds it instantly
TORCH_HUB_PATH="$TARGET_DIR/torch_home/hub"
mkdir -p "$TORCH_HUB_PATH"
curl -L -k https://github.com/facebookresearch/dinov3/zipball/main -o "$TORCH_HUB_PATH/main.zip"
unzip -q "$TORCH_HUB_PATH/main.zip" -d "$TORCH_HUB_PATH"
rm -rf "$TORCH_HUB_PATH/facebookresearch_dinov3_main"
mv "$TORCH_HUB_PATH"/facebookresearch-dinov3-* "$TORCH_HUB_PATH/facebookresearch_dinov3_main"
rm "$TORCH_HUB_PATH/main.zip"
touch "$TORCH_HUB_PATH/trusted_list"

# MoGe-2
# Omitting --local-dir forces the CLI to build the native blobs/snapshots cache tree
hf download Ruicheng/moge-2-vitl-normal model.pt

echo "Download complete."



# # 1. Depth Anything v2 (vitl)
# hf download depth-anything/Depth-Anything-V2-Large depth_anything_v2_vitl.pth \
#   --local-dir "$TARGET_DIR"

# # 2. Diffusion-VAS Amodal Segmentation & Content Completion (Full Directories)
# hf download kaihuac/diffusion-vas-amodal-segmentation \
#   --local-dir "$TARGET_DIR/diffusion-vas-amodal-segmentation"
# touch "$TARGET_DIR/diffusion-vas-amodal-segmentation/.complete"

# hf download kaihuac/diffusion-vas-content-completion \
#   --local-dir "$TARGET_DIR/diffusion-vas-content-completion"
# touch "$TARGET_DIR/diffusion-vas-content-completion/.complete"

# # 3. MoGe-2 ViTL Normal
# hf download Ruicheng/moge-2-vitl-normal model.pt \
#   --local-dir "$TARGET_DIR/moge-2-vitl-normal"