from fastapi import APIRouter
from routes.v1 import video

api_router = APIRouter(prefix="/v1")

# Mount the video router
api_router.include_router(video.router, prefix="/video", tags=["Video Processing"])