from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import (HTTPBasic, HTTPBasicCredentials,
                              OAuth2PasswordBearer)
from sqlalchemy.orm import Session

from app import getSession, logger
from app.core.config.config import settings
from app.core.enum import RES_CUSTOM_CODE_ENUM
from app.core.util.utils import Utils

from app.models.auth_model import SERVER_CLIENT_MODEL, SERVER_AUTH_MODEL
import traceback

reuseable_basic_auth = HTTPBasic()
reuseable_oauth = OAuth2PasswordBearer(
    tokenUrl        = f'{settings.API_V1_0_0_STR}/auth/form/login'
    , scheme_name   = 'JWT'
    , auto_error    = False
)


async def CheckBearerAuthorization(token: str = Depends(reuseable_oauth), session: Session = Depends(getSession)) -> SERVER_CLIENT_MODEL:
    try:

        server = Utils.get_server(session=session)

        client = None
        for c in server.clients:
            if c.authentication == token and c.type == 'Bearer':
                client = c
                break

        if not client:
            raise Exception('')

        return client

    except Exception:
        raise HTTPException(
            status_code = status.HTTP_400_BAD_REQUEST
            , detail    = 'Unauthorized.'
        )
    

async def CheckSystemAuthorization(
        request      : Request
        , credentials: Annotated[HTTPBasicCredentials, Depends(reuseable_basic_auth)]
        , session    : Session = Depends(getSession)
    ) -> SERVER_AUTH_MODEL:

    try:
        systemAuth = session.query(SERVER_AUTH_MODEL).filter(
            SERVER_AUTH_MODEL.username   == credentials.username
            , SERVER_AUTH_MODEL.password == credentials.password
            , SERVER_AUTH_MODEL.active   == '1'
        ).first()

        if not systemAuth:
            raise Exception('systemAuth Not found')

        if not settings.REQUIRE_ROUTE_PERMISSIONS:
            return systemAuth

        route_path = str(request.scope['route'].path)
        full_path  = str(request.url.path)
        logger.info(f'Auth route check route_path={route_path} full_path={full_path}')
        for system_access_api_url in systemAuth.system.system_access_api_urls:
            if '/' + system_access_api_url.api_url.uri == str(request.scope['route'].path) and system_access_api_url.api_url.method == str(request.method):
                return systemAuth
        raise Exception('no permission to access route.')

    except Exception as e:
        logger.error('CheckSystemAuthorization Exception', e)
        raise HTTPException(
            status_code = status.HTTP_401_UNAUTHORIZED
            , detail    = RES_CUSTOM_CODE_ENUM.AUTHENTICATED_FAILED
        )