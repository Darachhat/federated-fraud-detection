from typing          import List

from sqlalchemy.orm     import Session
from fastapi            import APIRouter, Depends
from app.core.system.db import getSession

from app.schemas.base_schema     import IResponseBase
from app.schemas.templete_schema import TEMPLETE_SCHEMA_OUT

from app.services.templete_service import TempleteService

from fastapi import APIRouter


router = APIRouter()

@router.get("/templete"
    , summary="Templete API"
    , description="This is a templete API endpoint. You can use this as a starting"
    , response_model=IResponseBase[list[TEMPLETE_SCHEMA_OUT]]
)
async def list_templetes(
    session : Session = Depends(getSession)
):
    templetes = await TempleteService.get_templete(
        session = session
    )

    return IResponseBase(List[TEMPLETE_SCHEMA_OUT])(
        data              = templetes
        , response_status = 200
        , response_code   = 1
        , response_msg    = "Templete list retrieved successfully."
    )