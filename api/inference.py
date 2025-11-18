"""
模型推理模块
"""
import torch
import numpy as np
from PIL import Image
import io
import base64
import sys
import os

# 添加模型路径
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from model.cnn_model import MNISTNet


class MNISTInference:
    """MNIST模型推理类"""

    def __init__(self, model_path='model/best_model.pth', device=None):
        """
        初始化推理器

        Args:
            model_path: 模型权重文件路径
            device: 运行设备，默认自动选择
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 加载模型
        self.model = MNISTNet().to(self.device)

        if os.path.exists(model_path):
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device)
            )
            self.model.eval()
            print(f"模型加载成功: {model_path}")
        else:
            print(f"警告: 模型文件不存在 {model_path}，使用未训练的模型")
            self.model.eval()

    def preprocess_image(self, image):
        """
        预处理图像

        Args:
            image: PIL Image对象

        Returns:
            tensor: 处理后的张量
        """
        # 转换为灰度图
        if image.mode != 'L':
            image = image.convert('L')

        # 调整大小为28x28
        image = image.resize((28, 28), Image.Resampling.LANCZOS)

        # 转换为numpy数组并归一化
        img_array = np.array(image, dtype=np.float32)

        # 反转颜色（MNIST是白底黑字，但手写通常是黑底白字）
        img_array = 255 - img_array

        # 归一化到[0, 1]
        img_array = img_array / 255.0

        # 标准化（使用MNIST的均值和标准差）
        mean, std = 0.1307, 0.3081
        img_array = (img_array - mean) / std

        # 转换为torch tensor并添加batch和channel维度
        tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)

        return tensor.to(self.device)

    def predict_from_image(self, image):
        """
        从PIL Image预测

        Args:
            image: PIL Image对象

        Returns:
            dict: 包含预测结果的字典
        """
        # 预处理
        input_tensor = self.preprocess_image(image)

        # 推理
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)

        # 获取预测结果
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()

        # 获取所有类别的概率
        all_probabilities = {
            str(i): float(probabilities[0][i].item())
            for i in range(10)
        }

        return {
            'predicted_digit': predicted_class,
            'confidence': confidence,
            'probabilities': all_probabilities
        }

    def predict_from_base64(self, base64_string):
        """
        从base64编码的图像预测

        Args:
            base64_string: base64编码的图像字符串

        Returns:
            dict: 包含预测结果的字典
        """
        # 解码base64
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]

        image_bytes = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(image_bytes))

        return self.predict_from_image(image)

    def predict_from_file(self, file_path):
        """
        从文件路径预测

        Args:
            file_path: 图像文件路径

        Returns:
            dict: 包含预测结果的字典
        """
        image = Image.open(file_path)
        return self.predict_from_image(image)


# 全局推理器实例（单例模式）
_inference_instance = None


def get_inference_instance(model_path='model/best_model.pth'):
    """获取推理器单例"""
    global _inference_instance
    if _inference_instance is None:
        _inference_instance = MNISTInference(model_path)
    return _inference_instance


if __name__ == '__main__':
    # 测试推理
    print("测试推理模块...")

    # 创建一个测试图像（随机噪声）
    test_image = Image.new('L', (28, 28), color=0)
    inference = MNISTInference()

    result = inference.predict_from_image(test_image)
    print(f"预测结果: {result['predicted_digit']}")
    print(f"置信度: {result['confidence']:.4f}")
    print(f"所有概率: {result['probabilities']}")
