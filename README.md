# MNIST手写数字识别 - CNN + FastAPI + Docker

基于CNN深度学习的手写数字识别系统，提供完整的训练、推理和Web服务部署方案。

## 项目简介

本项目实现了一个端到端的MNIST手写数字识别系统，包括：
- 改进的LeNet-5卷积神经网络模型
- FastAPI RESTful API服务
- 交互式Web前端界面
- Docker容器化部署

## 技术栈

- **深度学习**: PyTorch 2.0+
- **Web框架**: FastAPI + Uvicorn
- **前端**: HTML5 Canvas + JavaScript
- **部署**: Docker + Docker Compose
- **Python版本**: 3.10+

## 项目结构

```
minst-bs/
├── model/
│   ├── cnn_model.py          # CNN模型定义
│   ├── train.py              # 训练脚本
│   └── best_model.pth        # 训练好的模型权重（训练后生成）
├── api/
│   ├── main.py               # FastAPI主服务
│   ├── schemas.py            # 数据模型
│   └── inference.py          # 推理逻辑
├── frontend/
│   └── index.html            # Web前端界面
├── tests/
│   └── test_api.py           # API测试
├── requirements.txt          # Python依赖
├── Dockerfile               # Docker镜像配置
├── docker-compose.yml       # Docker编排
└── README.md               # 本文档
```

## 快速开始

### 方式1: 本地运行

#### 1. 安装依赖

```bash
cd minst-bs
pip install -r requirements.txt
```

#### 2. 训练模型

```bash
cd model
python train.py
```

训练配置：
- 训练轮数: 10 epochs
- 批次大小: 128
- 学习率: 0.001
- 优化器: Adam
- 预期准确率: >99%
- 训练时间: 约5-10分钟（CPU）

#### 3. 启动API服务

```bash
cd ..
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

#### 4. 访问服务

- Web界面: http://localhost:8000
- API文档: http://localhost:8000/docs
- 健康检查: http://localhost:8000/health

### 方式2: Docker部署（推荐）

#### 1. 先训练模型（在本地）

```bash
cd model
python train.py
```

#### 2. 构建并启动Docker容器

```bash
cd ..
docker-compose up --build
```

#### 3. 访问服务

访问地址同上。容器会自动挂载model目录，使用训练好的模型。

## API接口说明

### 1. 健康检查

```bash
GET /health
```

响应:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu"
}
```

### 2. 预测（Base64图像）

```bash
POST /predict
Content-Type: application/json

{
  "image": "data:image/png;base64,iVBORw0KG..."
}
```

响应:
```json
{
  "predicted_digit": 7,
  "confidence": 0.9876,
  "probabilities": {
    "0": 0.001,
    "1": 0.002,
    ...
    "9": 0.0001
  }
}
```

### 3. 预测（文件上传）

```bash
POST /predict/upload
Content-Type: multipart/form-data

file: <image_file>
```

### 4. 模型信息

```bash
GET /model/info
```

响应:
```json
{
  "model_name": "MNISTNet",
  "architecture": "CNN (LeNet-5 improved)",
  "input_size": "1x28x28",
  "output_classes": 10,
  "device": "cpu",
  "total_parameters": 431946,
  "trainable_parameters": 431946,
  "framework": "PyTorch"
}
```

## 模型架构

### MNISTNet (改进的LeNet-5)

```
输入: 1x28x28 灰度图像
    ↓
Conv1: 32个3x3卷积核 + BatchNorm + ReLU + MaxPool(2x2)
    ↓ 32x14x14
Conv2: 64个3x3卷积核 + BatchNorm + ReLU + MaxPool(2x2)
    ↓ 64x7x7
Conv3: 128个3x3卷积核 + BatchNorm + ReLU + MaxPool(2x2)
    ↓ 128x3x3
Flatten: 1152维向量
    ↓
FC1: 256 + ReLU + Dropout(0.5)
    ↓
FC2: 10 (输出层)
    ↓
Softmax: 概率分布
```

### 模型特点

- 总参数量: 431,946
- 使用BatchNormalization加速训练
- Dropout防止过拟合
- 数据增强：随机旋转、平移

## 测试

运行API测试:

```bash
cd tests
python test_api.py
```

或使用pytest:

```bash
pip install pytest httpx
pytest tests/test_api.py -v
```

## 使用示例

### Python客户端调用

```python
import requests
import base64
from PIL import Image
import io

# 读取图像
image = Image.open("digit.png")
buffered = io.BytesIO()
image.save(buffered, format="PNG")
img_str = base64.b64encode(buffered.getvalue()).decode()

# 发送请求
response = requests.post(
    "http://localhost:8000/predict",
    json={"image": f"data:image/png;base64,{img_str}"}
)

result = response.json()
print(f"预测数字: {result['predicted_digit']}")
print(f"置信度: {result['confidence']:.4f}")
```

### cURL调用

```bash
curl -X POST "http://localhost:8000/predict/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_digit.png"
```

## 性能指标

- 训练准确率: 99.5%+
- 测试准确率: 99.2%+
- 推理时间: <100ms (CPU)
- 模型大小: ~1.7MB

## 常见问题

### 1. 模型未加载

确保先运行训练脚本生成`model/best_model.pth`文件。

### 2. CUDA不可用

项目默认使用CPU。如需使用GPU，确保安装了CUDA版本的PyTorch。

### 3. Docker容器无法访问

检查端口8000是否被占用，或修改`docker-compose.yml`中的端口映射。

### 4. 识别准确率低

- 确保输入图像是28x28或等比例缩放
- 图像应为灰度图
- 数字应居中且清晰

## 开发计划

- [ ] 支持GPU加速推理
- [ ] 添加模型量化以减小体积
- [ ] 实现批量预测接口
- [ ] 添加Prometheus监控
- [ ] 支持更多数据集

## 许可证

MIT License

## 作者

PyTorch专家讲师

## 参考资料

- [PyTorch官方文档](https://pytorch.org/docs/)
- [FastAPI文档](https://fastapi.tiangolo.com/)
- [MNIST数据集](http://yann.lecun.com/exdb/mnist/)
- [LeNet-5论文](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf)
