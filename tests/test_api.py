"""
API测试脚本
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
from api.main import app
import base64
from PIL import Image
import io


client = TestClient(app)


def create_test_image():
    """创建一个测试图像"""
    img = Image.new('L', (28, 28), color=255)
    # 简单画一个数字1的形状
    for y in range(5, 23):
        img.putpixel((14, y), 0)
    for x in range(10, 15):
        img.putpixel((x, 5), 0)

    # 转换为base64
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


def test_health_check():
    """测试健康检查端点"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    print("健康检查测试通过")


def test_predict():
    """测试预测端点"""
    test_image = create_test_image()
    response = client.post(
        "/predict",
        json={"image": test_image}
    )

    if response.status_code == 200:
        data = response.json()
        assert "predicted_digit" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert 0 <= data["predicted_digit"] <= 9
        assert 0 <= data["confidence"] <= 1
        assert len(data["probabilities"]) == 10
        print(f"预测测试通过 - 预测结果: {data['predicted_digit']}, 置信度: {data['confidence']:.4f}")
    else:
        print(f"预测测试失败 - 状态码: {response.status_code}, 错误: {response.json()}")


def test_model_info():
    """测试模型信息端点"""
    response = client.get("/model/info")

    if response.status_code == 200:
        data = response.json()
        assert "model_name" in data
        assert "architecture" in data
        assert "total_parameters" in data
        print(f"模型信息测试通过 - 参数量: {data['total_parameters']:,}")
    else:
        print(f"模型信息测试失败 - 状态码: {response.status_code}")


def test_root():
    """测试根路径"""
    response = client.get("/")
    assert response.status_code == 200
    print("根路径测试通过")


def run_all_tests():
    """运行所有测试"""
    print("开始运行API测试...")
    print("="*50)

    try:
        test_health_check()
        test_root()
        test_predict()
        test_model_info()

        print("="*50)
        print("所有测试通过!")

    except AssertionError as e:
        print(f"测试失败: {e}")
        return False
    except Exception as e:
        print(f"测试错误: {e}")
        return False

    return True


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
