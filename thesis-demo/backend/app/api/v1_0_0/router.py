from fastapi import APIRouter

from app.api.v1_0_0.handler import thesis_handler

router = APIRouter()

router.include_router(thesis_handler.router, prefix="", tags=["Thesis API"])