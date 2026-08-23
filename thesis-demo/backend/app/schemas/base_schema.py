
from typing     import Generic, Optional, TypeVar
from pydantic   import BaseModel, Field
from ulid       import ULID
from uuid       import UUID

DataType = TypeVar("DataType")


def _get_trace_id() -> str:
    """Generate a ULID for trace_id."""
    return str(ULID())


class Base(BaseModel):
    """Base Pydantic model with common configuration."""
    class Config:
        from_attributes = True
        use_enum_values = True
        json_encoders = {
            UUID: lambda v: str(v)
        }


class IResponseBase(BaseModel, Generic[DataType]): # Standard fields (required for all endpoints)
    trace_id         : str                = Field(default_factory=_get_trace_id)
    data             : Optional[DataType] = None
    response_status  : int
    response_code    : int
    response_msg     : str
