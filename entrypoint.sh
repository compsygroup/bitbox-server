#!/bin/bash
set -e

MOUNT_DIR="/app/models"
BFM_FILE="$MOUNT_DIR/01_MorphableModel.mat"
DIR_3DI="/app/3DI"
DIR_FB="/app/FacialBasis"
DIR_SAM="/app/SAM-3D-Body"

# --------------------------------------------------------------
# BFM Model Initialization
# --------------------------------------------------------------
if [ -d "$MOUNT_DIR/MMs_3DI" ] && [ -d "$MOUNT_DIR/MMs_FB" ]; then
    echo "Found previously generated BFM models in mounted volume. Copying to app directories..."
    cp -r "$MOUNT_DIR/MMs_3DI/"* "$DIR_3DI/models/MMs/"
    cp -r "$MOUNT_DIR/MMs_FB/"* "$DIR_FB/models/MMs/"
    cp -r "$MOUNT_DIR/MMs_FB/BFMmm-23660" "$DIR_FB/data/"
else
    if [ -f "$BFM_FILE" ]; then
        echo "Found 01_MorphableModel.mat. Generating BFM derivatives..."
        
        export LD_LIBRARY_PATH=/opt/opencv-4.8.1/lib:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH
        
        echo "Processing 3DI BFM..."
        cp "$BFM_FILE" "$DIR_3DI/models/raw/"
        cd "$DIR_3DI/models"
        /envs/env_3di/bin/python prepare_BFM.py > /dev/null 2>&1
        
        echo "Processing FacialBasis BFM..."
        cp "$BFM_FILE" "$DIR_FB/data/raw/"
        cd "$DIR_FB"
        /envs/env_3di/bin/python prepare_BFM.py > /dev/null 2>&1
        cp -rf "$DIR_FB/data/BFMmm-23660" "$DIR_FB/models/MMs/."
        
        echo "Persisting generated models to host volume for future runs..."
        mkdir -p "$MOUNT_DIR/MMs_3DI" "$MOUNT_DIR/MMs_FB"
        cp -r "$DIR_3DI/models/MMs/"* "$MOUNT_DIR/MMs_3DI/"
        cp -r "$DIR_FB/models/MMs/"* "$MOUNT_DIR/MMs_FB/"
        
        rm -f "$DIR_3DI/models/raw/01_MorphableModel.mat"
        rm -f "$DIR_FB/data/raw/01_MorphableModel.mat"
        
        echo "Generation complete."
    else
        echo "======================================================================"
        echo "WARNING: BFM Face Model missing!"
        echo "The file 01_MorphableModel.mat was not found in $MOUNT_DIR."
        echo "You will not be able to use 3DI or FacialBasis."
        echo "======================================================================"
    fi
fi

# --------------------------------------------------------------
# SAM-3D-Body Checkpoint Initialization
# --------------------------------------------------------------
if [ -d "$MOUNT_DIR/sam_models" ]; then
    echo "Found SAM-3D-Body models. Linking to application directory..."
    # Create a symlink from the mounted volume directly to where SAM expects them
    ln -sfn "$MOUNT_DIR/sam_models" "$DIR_SAM/checkpoints"
    #/envs/env_sam3dbody/bin/python /app/SAM-3D-Body/scripts/setup.py --ckpt-root /app/SAM-3D-Body/checkpoints

    export FVCORE_CACHE="$MOUNT_DIR/sam_models/fvcore_cache"
    export TORCH_HOME="$MOUNT_DIR/sam_models/torch_home"
    export HF_HOME="$MOUNT_DIR/sam_models/hf_cache"
else
    echo "======================================================================"
    echo "WARNING: SAM-3D-Body Checkpoints missing!"
    echo "The directory 'sam_models' was not found in $MOUNT_DIR."
    echo "You will not be able to use SAM-3D-Body."
    echo "======================================================================"
fi

cd /app
exec "$@"



# # --------------------------------------------------------------
# # SAM-Body4D Checkpoint Initialization
# # --------------------------------------------------------------
# if [ -d "$MOUNT_DIR/sam_models" ]; then
#     echo "Found SAM-Body4D models. Linking to application directory..."
#     # Create a symlink from the mounted volume directly to where SAM expects them
#     ln -sfn "$MOUNT_DIR/sam_models" "$DIR_SAM/checkpoints"
#     /envs/env_sambody/bin/python /app/SAM-Body4D/scripts/setup.py --ckpt-root /app/SAM-Body4D/checkpoints
# else
#     echo "======================================================================"
#     echo "WARNING: SAM-Body4D Checkpoints missing!"
#     echo "The directory 'sam_models' was not found in $MOUNT_DIR."
#     echo "You will not be able to use SAM-Body4D."
#     echo "======================================================================"
# fi