"""
Pydantic数据模型定义
"""
from pydantic import BaseModel, Field
from typing import Dict, Optional


class PredictionRequest(BaseModel):
    """预测请求模型"""
    image: str = Field(
        ...,
        description="Base64编码的图像数据，支持data:image/png;base64,前缀"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
            }
        }


class PredictionResponse(BaseModel):
    """预测响应模型"""
    predicted_digit: int = Field(
        ...,
        description="预测的数字（0-9）",
        ge=0,
        le=9
    )
    confidence: float = Field(
        ...,
        description="预测置信度（0-1）",
        ge=0,
        le=1
    )
    probabilities: Dict[str, float] = Field(
        ...,
        description="所有数字的概率分布"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "predicted_digit": 7,
                "confidence": 0.9876,
                "probabilities": {
                    "0": 0.001,
                    "1": 0.002,
                    "2": 0.003,
                    "3": 0.001,
                    "4": 0.002,
                    "5": 0.001,
                    "6": 0.002,
                    "7": 0.9876,
                    "8": 0.0003,
                    "9": 0.0001
                }
            }
        }


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = Field(default="healthy", description="服务状态")
    model_loaded: bool = Field(default=False, description="模型是否已加载")
    device: Optional[str] = Field(default=None, description="运行设备")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "device": "cpu"
            }
        }


class ErrorResponse(BaseModel):
    """错误响应模型"""
    error: str = Field(..., description="错误信息")
    detail: Optional[str] = Field(None, description="详细错误信息")

    class Config:
        json_schema_extra = {
            "example": {
                "error": "Invalid image format",
                "detail": "Unable to decode base64 image"
            }
        }
