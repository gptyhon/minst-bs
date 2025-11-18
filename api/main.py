"""
FastAPI主服务
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
import io
import os
import sys

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from api.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    ErrorResponse
)
from api.inference import get_inference_instance


# 创建FastAPI应用
app = FastAPI(
    title="MNIST数字识别API",
    description="基于CNN的手写数字识别服务",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件
frontend_path = os.path.join(os.path.dirname(__file__), "../frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")


# 全局变量
inference = None


@app.on_event("startup")
async def startup_event():
    """启动时加载模型"""
    global inference
    model_path = os.path.join(os.path.dirname(__file__), "../model/best_model.pth")
    inference = get_inference_instance(model_path)
    print("模型加载完成，服务已启动")


@app.get("/", response_class=HTMLResponse)
async def root():
    """首页 - 返回前端界面"""
    html_path = os.path.join(os.path.dirname(__file__), "../frontend/index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    else:
        return HTMLResponse(
            content="""
            <h1>MNIST数字识别API</h1>
            <p>API文档: <a href="/docs">/docs</a></p>
            <p>前端界面文件不存在，请运行训练脚本生成模型后使用API</p>
            """
        )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    import torch
    return HealthResponse(
        status="healthy",
        model_loaded=inference is not None,
        device=str(inference.device) if inference else None
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    从base64编码的图像预测数字

    - **image**: Base64编码的图像数据
    """
    if inference is None:
        raise HTTPException(
            status_code=503,
            detail="模型未加载，请先训练模型"
        )

    try:
        result = inference.predict_from_base64(request.image)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"预测失败: {str(e)}"
        )


@app.post("/predict/upload", response_model=PredictionResponse)
async def predict_upload(file: UploadFile = File(...)):
    """
    从上传的图像文件预测数字

    - **file**: 图像文件（PNG, JPG等）
    """
    if inference is None:
        raise HTTPException(
            status_code=503,
            detail="模型未加载，请先训练模型"
        )

    # 验证文件类型
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="文件必须是图像格式"
        )

    try:
        # 读取图像
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        # 预测
        result = inference.predict_from_image(image)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"预测失败: {str(e)}"
        )


@app.get("/model/info")
async def model_info():
    """获取模型信息"""
    if inference is None:
        raise HTTPException(
            status_code=503,
            detail="模型未加载"
        )

    import torch

    # 计算模型参数量
    total_params = sum(p.numel() for p in inference.model.parameters())
    trainable_params = sum(
        p.numel() for p in inference.model.parameters() if p.requires_grad
    )

    return {
        "model_name": "MNISTNet",
        "architecture": "CNN (LeNet-5 improved)",
        "input_size": "1x28x28",
        "output_classes": 10,
        "device": str(inference.device),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "framework": "PyTorch",
        "pytorch_version": torch.__version__
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理"""
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            detail=str(exc)
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
