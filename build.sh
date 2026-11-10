#!/bin/bash
set -e

IMAGE_NAME="bitbox-server:optimized"

echo "Cleaning up old containers..."
# Find and remove only the containers using this specific image
CONTAINERS=$(docker ps -a -q --filter ancestor=$IMAGE_NAME)
if [ -n "$CONTAINERS" ]; then
    docker rm -vf $CONTAINERS
fi

echo "Removing old image..."
# Remove the image using its name/tag, suppressing errors if it doesn't exist yet
docker rmi -f $IMAGE_NAME 2>/dev/null || true

echo "Rebuilding $IMAGE_NAME..."
docker build . -t $IMAGE_NAME