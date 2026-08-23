#!/bin/bash
set -e

MOUNT_DIR="/app/bfm_model"
BFM_FILE="$MOUNT_DIR/01_MorphableModel.mat"
DIR_3DI="/app/3DI"
DIR_FB="/app/FacialBasis"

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
        echo "To enable these features, obtain the file legally and mount it."
        echo "Example: docker run -v /path/to/your/bfm:/app/bfm_model bitbox-server"
        echo "======================================================================"
    fi
fi

cd /workspace
exec "$@"