from fastapi import APIRouter

from app.api.v1_0_0.handler import templete_handler, thesis_handler

router = APIRouter()

router.include_router(templete_handler.router, prefix="" , tags=["Templete API"])
router.include_router(thesis_handler.router, prefix="", tags=["Thesis API"])