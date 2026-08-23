from typing import List
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).parent.parent.parent.parent / '.env'),
        env_file_encoding='utf-8',
        extra='ignore'
    )
    
    PROJECT_NAME                  : str       = 'Templete API'
    API_V1_0_0_STR                : str       = '/api/v1.0.0'
    WHITE_LIST_CORS               : List[str] = ['*']
    BACKEND_CORS_ORIGINS          : List[str] = ['*']

    ENV                           : str
    ENV_LIST                      : List[str] = ['LOCAL', 'DEV', 'STAGING', 'UAT', 'PROD']
    PORT                          : int

    # DATA BASE
    DB_USER                       : str
    DB_PASS                       : str
    DB_HOST                       : str
    DB_PORT                       : str
    DB_NAME                       : str
    DB_DIALECT                    : str
    DB_SSL                        : str

    REDIS_SERVER                  : str
    REDIS_PORT                    : str
    REDIS_PASSWORD                : str


    @field_validator('ENV'
                     , 'DB_USER'
                     , 'DB_PASS'
                     , 'DB_HOST'
                     , 'DB_PORT'
                     , 'DB_NAME'
                     , 'DB_DIALECT'
                     , 'DB_SSL'
                     , 'REDIS_SERVER'
                     , 'REDIS_PORT'
    )
    @classmethod
    def validate_required_config(cls, v: str) -> str:
        """Validate that required configuration values are not empty."""
        if not v or not v.strip():
            raise ValueError('Configuration value is required and cannot be empty')
        return v.strip()
    
    @field_validator('PORT', mode='before')
    @classmethod
    def validate_positive_int(cls, v) -> int:
        """Validate that integer configuration values are positive."""
        if isinstance(v, str):
            v = int(v)
        if v <= 0:
            raise ValueError('Configuration value must be greater than 0')
        return v


settings = Settings()