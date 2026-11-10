#!/bin/bash
set -e

MOUNT_DIR="/app/models"
BFM_FILE="$MOUNT_DIR/01_MorphableModel.mat"
DIR_3DI="/app/3DI"
DIR_FB="/app/FacialBasis"
DIR_SAM="/app/SAM-3D-Body"
DIR_TALKNET="/app/TalkNet-ASD"
DIR_TRACE="/app/Trace"

# Define Cache Paths (Shared across multiple apps like TRACE, SAM, etc.)
export FVCORE_CACHE="$MOUNT_DIR/cache/fvcore_cache"
export TORCH_HOME="$MOUNT_DIR/cache/torch_home"
export HF_HOME="$MOUNT_DIR/cache/hf_cache"

echo "Initializing BitBox Models..."

# --------------------------------------------------------------
# 3DI / FacialBasis Shared Assets
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/facial_basis/Exp_Pca.bin" ]; then
    echo "[OK] Found Exp_Pca.bin. Linking..."
    ln -sfn "$MOUNT_DIR/facial_basis/Exp_Pca.bin" "$DIR_3DI/models/raw/Exp_Pca.bin"
    ln -sfn "$MOUNT_DIR/facial_basis/Exp_Pca.bin" "$DIR_FB/data/raw/Exp_Pca.bin"
else
    echo "[WARNING] Exp_Pca.bin missing in $MOUNT_DIR/facial_basis/. 3DI/FacialBasis will fail."
fi

# --------------------------------------------------------------
# FacialBasis Weights
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/facial_basis/backbone.pth" ]; then
    echo "[OK] Found FacialBasis models. Linking..."
    ln -sfn "$MOUNT_DIR/facial_basis/backbone.pth" "$DIR_FB/checkpoints/backbone.pth"
    ln -sfn "$MOUNT_DIR/facial_basis/medium_model15.00combined_celeb_ytfacesresnet50139979True1e-05-2-BFMmm-23660UNL_STORED.pth" "$DIR_FB/checkpoints/"
    ln -sfn "$MOUNT_DIR/facial_basis/sep_modelv3SP15.00combined_celeb_ytfacesresnet501e-052True139979_V2.pth" "$DIR_FB/checkpoints/"
    ln -sfn "$MOUNT_DIR/facial_basis/resnet50-0676ba61.pth" "$DIR_FB/models/checkpoints/resnet50-0676ba61.pth"
else
    echo "[WARNING] FacialBasis weights missing in $MOUNT_DIR/facial_basis/. FacialBasis will fail."
fi

# --------------------------------------------------------------
# BFM Model Initialization (3DI / FacialBasis)
# --------------------------------------------------------------
if [ -d "$MOUNT_DIR/MMs_3DI" ] && [ -d "$MOUNT_DIR/MMs_FB" ]; then
    echo "[OK] Found previously generated BFM models. Copying..."
    cp -rf "$MOUNT_DIR/MMs_3DI/"* "$DIR_3DI/models/MMs/"
    cp -rf "$MOUNT_DIR/MMs_FB/"* "$DIR_FB/models/MMs/"
    cp -rf "$MOUNT_DIR/MMs_FB/BFMmm-23660" "$DIR_FB/data/"
else
    if [ -f "$BFM_FILE" ]; then
        echo "[OK] Found 01_MorphableModel.mat. Generating BFM derivatives..."
        export LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH
        
        ln -sfn "$BFM_FILE" "$DIR_3DI/models/raw/"
        cd "$DIR_3DI/models" && /envs/bitbox/bin/python prepare_BFM.py > /dev/null 2>&1
        
        ln -sfn "$BFM_FILE" "$DIR_FB/data/raw/"
        cd "$DIR_FB" && /envs/bitbox/bin/python prepare_BFM.py > /dev/null 2>&1
        cp -rf "$DIR_FB/data/BFMmm-23660" "$DIR_FB/models/MMs/."
        
        mkdir -p "$MOUNT_DIR/MMs_3DI" "$MOUNT_DIR/MMs_FB"
        cp -r "$DIR_3DI/models/MMs/"* "$MOUNT_DIR/MMs_3DI/"
        cp -r "$DIR_FB/models/MMs/"* "$MOUNT_DIR/MMs_FB/"
        
        rm -f "$DIR_3DI/models/raw/01_MorphableModel.mat" "$DIR_FB/data/raw/01_MorphableModel.mat"
    else
        echo "[WARNING] BFM Face Model missing! 01_MorphableModel.mat not found in $MOUNT_DIR. 3DI/FacialBasis will fail."
    fi
fi

# --------------------------------------------------------------
# OpenFace Models
# --------------------------------------------------------------
if [ -d "$MOUNT_DIR/openface_models" ]; then
    echo "[OK] Found OpenFace models in cache. Linking..."
    DEST_DIR="/app/OpenFace/build/bin/model/patch_experts"
    mkdir -p "$DEST_DIR"
    
    ln -sfn "$MOUNT_DIR/openface_models/cen_patches_0.25_of.dat" "$DEST_DIR/cen_patches_0.25_of.dat"
    ln -sfn "$MOUNT_DIR/openface_models/cen_patches_0.35_of.dat" "$DEST_DIR/cen_patches_0.35_of.dat"
    ln -sfn "$MOUNT_DIR/openface_models/cen_patches_0.50_of.dat" "$DEST_DIR/cen_patches_0.50_of.dat"
    ln -sfn "$MOUNT_DIR/openface_models/cen_patches_1.00_of.dat" "$DEST_DIR/cen_patches_1.00_of.dat"
else
    echo "[WARNING] OpenFace patch experts missing in $MOUNT_DIR/openface_models. OpenFace will fail."
fi

# --------------------------------------------------------------
# TalkNet-ASD Weights
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/talknet/pretrain_TalkSet.model" ]; then
    echo "[OK] Found TalkNet-ASD models. Linking..."
    ln -sfn "$MOUNT_DIR/talknet/pretrain_TalkSet.model" "$DIR_TALKNET/pretrain_TalkSet.model"
    ln -sfn "$MOUNT_DIR/talknet/sfd_face.pth" "$DIR_TALKNET/model/faceDetector/s3fd/sfd_face.pth"
else
    echo "[WARNING] TalkNet-ASD weights missing in $MOUNT_DIR/talknet/. TalkNet-ASD will fail."
fi

# --------------------------------------------------------------
# TRACE Weights
# --------------------------------------------------------------
if [ -f "$MOUNT_DIR/trace/yolov8n-face.pt" ]; then
    echo "[OK] Found TRACE models. Exporting paths..."
    export TRACE_YOLO="$MOUNT_DIR/trace/yolov8n-face.pt"
    export TRACE_ADAFACE="$MOUNT_DIR/trace/adaface_ir50_ms1mv2.ckpt"
else
    echo "[WARNING] TRACE weights missing in $MOUNT_DIR/trace/. Trace will fail."
fi

# --------------------------------------------------------------
# SAM-3D-Body Models
# --------------------------------------------------------------
if [ -d "$MOUNT_DIR/sam_models" ]; then
    echo "[OK] Found SAM-3D-Body models. Linking..."
    ln -sfn "$MOUNT_DIR/sam_models" "$DIR_SAM/checkpoints"
else
    echo "[WARNING] SAM-3D-Body Checkpoints missing in $MOUNT_DIR/sam_models/. SAM-3D-Body will fail."
fi

cd /app
exec "$@"