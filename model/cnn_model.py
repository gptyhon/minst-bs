"""
CNN模型定义 - 基于LeNet-5改进的MNIST分类网络
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTNet(nn.Module):
    """
    改进的LeNet-5卷积神经网络

    网络结构:
    - Conv1: 1x28x28 -> 32x28x28 -> MaxPool -> 32x14x14
    - Conv2: 32x14x14 -> 64x14x14 -> MaxPool -> 64x7x7
    - Conv3: 64x7x7 -> 128x7x7 -> MaxPool -> 128x3x3
    - FC1: 128*3*3=1152 -> 256
    - FC2: 256 -> 10
    """

    def __init__(self, dropout_rate=0.5):
        super(MNISTNet, self).__init__()

        # 卷积层
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 池化层
        self.pool = nn.MaxPool2d(2, 2)

        # 全连接层
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

        # Dropout防止过拟合
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        """前向传播"""
        # 第一层卷积: 1x28x28 -> 32x28x28 -> 32x14x14
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # 第二层卷积: 32x14x14 -> 64x14x14 -> 64x7x7
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # 第三层卷积: 64x7x7 -> 128x7x7 -> 128x3x3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # 展平: 128x3x3 -> 1152
        x = x.view(-1, 128 * 3 * 3)

        # 全连接层1: 1152 -> 256
        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        # 全连接层2: 256 -> 10
        x = self.fc2(x)

        return x

    def predict(self, x):
        """推理模式，返回预测类别和概率"""
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            probabilities = F.softmax(output, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1)
        return predicted_class, probabilities


def get_model(device='cpu', pretrained_path=None):
    """
    获取模型实例

    Args:
        device: 运行设备 ('cpu' 或 'cuda')
        pretrained_path: 预训练模型路径

    Returns:
        model: 模型实例
    """
    model = MNISTNet().to(device)

    if pretrained_path:
        model.load_state_dict(torch.load(pretrained_path, map_location=device))
        model.eval()

    return model


if __name__ == '__main__':
    # 测试模型结构
    model = MNISTNet()
    print("模型结构:")
    print(model)
    print("\n" + "="*50)

    # 测试前向传播
    test_input = torch.randn(1, 1, 28, 28)
    output = model(test_input)
    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
