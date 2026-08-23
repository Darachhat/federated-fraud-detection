from sqlalchemy.orm        import Session

from app.models.auth_model import SERVER_AUTH_MODEL
from app.models.templete_model import TEMPLEMTES_MODEL

from app.schemas.templete_schema import TEMPLETE_SCHEMA_OUT

class TempleteService:

    @staticmethod
    async def get_templete(
        session       : Session
    ) -> list[TEMPLETE_SCHEMA_OUT]:
        
        templete_data = session.query(TEMPLEMTES_MODEL).filter(
            TEMPLEMTES_MODEL.active == '1'
        )
        return [TEMPLETE_SCHEMA_OUT(
            code       = t.code
            , name_kh  = t.name_kh
            , name_en  = t.name_en
            , active   = t.active
            , logo_url = t.logo_url
        ) for t in templete_data]

        
