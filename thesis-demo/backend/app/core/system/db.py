from sqlalchemy import create_engine
from sqlalchemy.orm import Session as SessionType, sessionmaker

from app.core.config.config import settings

engine  = create_engine(
    f'{settings.DB_DIALECT}://{settings.DB_USER}:{settings.DB_PASS}@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}?sslmode={settings.DB_SSL}'
    , pool_size     = 10  # Maximum number of connections in the pool
    , max_overflow  = 5  # Number of connections allowed beyond `pool_size`
    , pool_timeout  = 10  # Seconds to wait for a connection to become available before raising an error
    , pool_recycle  = 1800  # Recycle connections after 30 minutes
    , echo          = False
)
Session = sessionmaker(bind=engine, autocommit=False,autoflush=False)

def getSession():
    try:
        session = Session()
        yield session
    finally:
        session.close()

def getStaticSession() -> SessionType:
    """Get a static session (caller is responsible for closing it)."""
    session = Session()
    return session
