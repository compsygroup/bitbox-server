#!/bin/bash
set -e

MOUNT_DIR="/app/models"
STATUS_FILE="$MOUNT_DIR/processor_status.json"
BFM_FILE="$MOUNT_DIR/01_MorphableModel.mat"

DIR_3DI="/app/3DI"
DIR_FB="/app/FacialBasis"
DIR_SAM="/app/SAM-3D-Body"
DIR_TALKNET="/app/TalkNet-ASD"
DIR_TRACE="/app/Trace"

# Define Cache Paths
export FVCORE_CACHE="$MOUNT_DIR/cache/fvcore_cache"
export TORCH_HOME="$MOUNT_DIR/cache/torch_home"
export HF_HOME="$MOUNT_DIR/cache/hf_cache"

# Initialize Status Tracking Variables
STATUS_3DI="false"
STATUS_FB="false"
STATUS_OF="false"
STATUS_TALKNET="false"
STATUS_TRACE="false"
STATUS_SAM="false"

echo "========================================"
echo "Initializing BitBox Processors..."
echo "========================================"

# --------------------------------------------------------------
# TRACE Initialization
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/trace/yolov8n-face.pt" ] && \
   [ -f "$MOUNT_DIR/trace/adaface_ir50_ms1mv2.ckpt" ]; then
    
    ln -sfn "$MOUNT_DIR/trace/yolov8n-face.pt" "$DIR_TRACE/weights"
    ln -sfn "$MOUNT_DIR/trace/adaface_ir50_ms1mv2.ckpt" "$DIR_TRACE/weights"
    export TRACE_YOLO="$MOUNT_DIR/trace/yolov8n-face.pt"
    export TRACE_ADAFACE="$MOUNT_DIR/trace/adaface_ir50_ms1mv2.ckpt"
    STATUS_TRACE="true"
    echo "[ENABLED] TRACE"
else
    echo "[DISABLED] TRACE : missing weights"
fi

# --------------------------------------------------------------
# 3DI Initialization
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/facial_basis/Exp_Pca.bin" ]; then
    ln -sfn "$MOUNT_DIR/facial_basis/Exp_Pca.bin" "$DIR_3DI/models/raw/Exp_Pca.bin"
    
    if [ -d "$MOUNT_DIR/MMs_3DI" ] && [ -n "$(ls -A "$MOUNT_DIR/MMs_3DI" 2>/dev/null)" ]; then
        cp -rf "$MOUNT_DIR/MMs_3DI/"* "$DIR_3DI/models/MMs/"
        STATUS_3DI="true"
        echo "[ENABLED] 3DI"
    elif [ -f "$BFM_FILE" ]; then
        export LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH
        ln -sfn "$BFM_FILE" "$DIR_3DI/models/raw/"
        cd "$DIR_3DI/models" && /envs/bitbox/bin/python prepare_BFM.py > /dev/null 2>&1
        
        mkdir -p "$MOUNT_DIR/MMs_3DI"
        cp -r "$DIR_3DI/models/MMs/"* "$MOUNT_DIR/MMs_3DI/"
        rm -f "$DIR_3DI/models/raw/01_MorphableModel.mat"
        STATUS_3DI="true"
        echo "[ENABLED] 3DI"
    else
        echo "[DISABLED] 3DI : missing 01_MorphableModel.mat"
    fi
else
    echo "[DISABLED] 3DI : missing Exp_Pca.bin"
fi

# --------------------------------------------------------------
# FacialBasis Initialization
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/facial_basis/Exp_Pca.bin" ] && \
   [ -f "$MOUNT_DIR/facial_basis/backbone.pth" ] && \
   [ -f "$MOUNT_DIR/facial_basis/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth" ] && \
   [ -f "$MOUNT_DIR/facial_basis/deploy.prototxt" ]; then
    
    ln -sfn "$MOUNT_DIR/facial_basis/Exp_Pca.bin" "$DIR_FB/data/raw/Exp_Pca.bin"
    ln -sfn "$MOUNT_DIR/facial_basis/backbone.pth" "$DIR_FB/checkpoints/backbone.pth"
    ln -sfn "$MOUNT_DIR/facial_basis/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth" "$DIR_FB/checkpoints/"
    ln -sfn "$MOUNT_DIR/facial_basis/sep_modelv3SP15.00combined_celeb_ytfacesresnet501e-052True139979_V2.pth" "$DIR_FB/checkpoints/"
    ln -sfn "$MOUNT_DIR/facial_basis/resnet50-0676ba61.pth" "$DIR_FB/models/checkpoints/resnet50-0676ba61.pth"
    mkdir -p "$DIR_FB/face_alignment/models"
    ln -sfn "$MOUNT_DIR/facial_basis/deploy.prototxt" "$DIR_FB/face_alignment/models/deploy.prototxt"
    ln -sfn "$MOUNT_DIR/facial_basis/res10_300x300_ssd_iter_140000_fp16.caffemodel" "$DIR_FB/face_alignment/models/res10_300x300_ssd_iter_140000_fp16.caffemodel"
    ln -sfn "$MOUNT_DIR/facial_basis/model_FAN_frozen.pb" "$DIR_FB/face_alignment/models/model_FAN_frozen.pb"

    if [ -d "$MOUNT_DIR/MMs_FB" ] && [ -n "$(ls -A "$MOUNT_DIR/MMs_FB" 2>/dev/null)" ]; then
        cp -rf "$MOUNT_DIR/MMs_FB/"* "$DIR_FB/models/MMs/"
        cp -rf "$MOUNT_DIR/MMs_FB/BFMmm-23660" "$DIR_FB/data/"
        STATUS_FB="true"
        echo "[ENABLED] FacialBasis"
    elif [ -f "$BFM_FILE" ]; then
        export LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH
        ln -sfn "$BFM_FILE" "$DIR_FB/data/raw/"
        cd "$DIR_FB" && /envs/bitbox/bin/python prepare_BFM.py > /dev/null 2>&1
        
        cp -rf "$DIR_FB/data/BFMmm-23660" "$DIR_FB/models/MMs/."
        mkdir -p "$MOUNT_DIR/MMs_FB"
        cp -r "$DIR_FB/models/MMs/"* "$MOUNT_DIR/MMs_FB/"
        rm -f "$DIR_FB/data/raw/01_MorphableModel.mat"
        STATUS_FB="true"
        echo "[ENABLED] FacialBasis"
    else
        echo "[DISABLED] FacialBasis : missing 01_MorphableModel.mat"
    fi
else
    echo "[DISABLED] FacialBasis : missing .pth weights"
fi

# --------------------------------------------------------------
# OpenFace Initialization
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/openface_models/cen_patches_0.25_of.dat" ] && \
   [ -f "$MOUNT_DIR/openface_models/cen_patches_1.00_of.dat" ]; then
    
    DEST_DIR="/app/OpenFace/build/bin/model/patch_experts"
    mkdir -p "$DEST_DIR"
    ln -sfn "$MOUNT_DIR/openface_models/"*.dat "$DEST_DIR/"
    STATUS_OF="true"
    echo "[ENABLED] OpenFace"
else
    echo "[DISABLED] OpenFace : missing patch experts .dat files"
fi

# --------------------------------------------------------------
# TalkNet-ASD Initialization
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/talknet/pretrain_TalkSet.model" ] && \
   [ -f "$MOUNT_DIR/talknet/sfd_face.pth" ]; then
    
    ln -sfn "$MOUNT_DIR/talknet/pretrain_TalkSet.model" "$DIR_TALKNET/pretrain_TalkSet.model"
    ln -sfn "$MOUNT_DIR/talknet/sfd_face.pth" "$DIR_TALKNET/model/faceDetector/s3fd/sfd_face.pth"
    STATUS_TALKNET="true"
    echo "[ENABLED] TalkNet-ASD"
else
    echo "[DISABLED] TalkNet-ASD : missing weights"
fi

# --------------------------------------------------------------
# SAM-3D-Body Initialization
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/sam_models/sam3/sam3.pt" ] && \
   [ -f "$MOUNT_DIR/sam_models/sam-3d-body-dinov3/model.ckpt" ] && \
   [ -f "$MOUNT_DIR/sam_models/moge-2-vitl-normal/model.pt" ]; then
    
    ln -sfn "$MOUNT_DIR/sam_models" "$DIR_SAM/checkpoints"
    STATUS_SAM="true"
    echo "[ENABLED] SAM-3D-Body"
else
    echo "[DISABLED] SAM-3D-Body : missing checkpoints"
fi

# --------------------------------------------------------------
# Output Status JSON for FastAPI Backend
# --------------------------------------------------------------
echo "========================================"
echo "Generating Processor Status JSON..."

cat <<EOF > "$STATUS_FILE"
{
  "processors": {
    "3di": $STATUS_3DI,
    "facialbasis": $STATUS_FB,
    "openface": $STATUS_OF,
    "talknet": $STATUS_TALKNET,
    "trace": $STATUS_TRACE,
    "sam3d_body": $STATUS_SAM
  },
  "timestamp": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
EOF

echo "Saved to: $STATUS_FILE"
echo "========================================"

cd /app
exec "$@"