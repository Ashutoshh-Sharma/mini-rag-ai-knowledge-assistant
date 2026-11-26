from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Schema for the API health check response."""

    status: str
    app_name: str
    environment: str
    version: str
    timestamp: str

