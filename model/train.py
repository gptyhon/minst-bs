"""
MNIST数据集训练脚本
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from cnn_model import MNISTNet


def get_data_loaders(batch_size=64, data_path='./data'):
    """
    获取训练和测试数据加载器

    Args:
        batch_size: 批次大小
        data_path: 数据存储路径

    Returns:
        train_loader, test_loader: 训练和测试数据加载器
    """
    # 数据预处理和增强
    train_transform = transforms.Compose([
        transforms.RandomRotation(10),  # 随机旋转±10度
        transforms.RandomAffine(0, translate=(0.1, 0.1)),  # 随机平移
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST数据集的均值和标准差
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 下载并加载MNIST数据集
    train_dataset = datasets.MNIST(
        root=data_path,
        train=True,
        download=True,
        transform=train_transform
    )

    test_dataset = datasets.MNIST(
        root=data_path,
        train=False,
        download=True,
        transform=test_transform
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    return train_loader, test_loader


def train_epoch(model, device, train_loader, criterion, optimizer, epoch):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        # 前向传播
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        # 打印进度
        if (batch_idx + 1) % 100 == 0:
            print(f'Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                  f'({100. * batch_idx / len(train_loader):.0f}%)]\t'
                  f'Loss: {loss.item():.6f}\t'
                  f'Acc: {100. * correct / total:.2f}%')

    avg_loss = running_loss / len(train_loader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


def test(model, device, test_loader, criterion):
    """测试模型"""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    test_loss /= len(test_loader)
    accuracy = 100. * correct / total

    print(f'\nTest set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{total} ({accuracy:.2f}%)\n')

    return test_loss, accuracy


def main():
    """主训练流程"""
    # 超参数设置
    BATCH_SIZE = 128
    EPOCHS = 10
    LEARNING_RATE = 0.001
    MODEL_SAVE_PATH = '../model/best_model.pth'

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 加载数据
    print('加载MNIST数据集...')
    train_loader, test_loader = get_data_loaders(BATCH_SIZE)
    print(f'训练集大小: {len(train_loader.dataset)}')
    print(f'测试集大小: {len(test_loader.dataset)}')

    # 创建模型
    model = MNISTNet().to(device)
    print('\n模型结构:')
    print(model)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # 训练循环
    best_accuracy = 0.0
    print('\n开始训练...')
    print('='*70)

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()

        # 训练
        train_loss, train_acc = train_epoch(
            model, device, train_loader, criterion, optimizer, epoch
        )

        # 测试
        test_loss, test_acc = test(model, device, test_loader, criterion)

        # 学习率调整
        scheduler.step()

        # 保存最佳模型
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f'保存最佳模型! 准确率: {best_accuracy:.2f}%')

        epoch_time = time.time() - start_time
        print(f'Epoch {epoch} 完成，耗时: {epoch_time:.2f}秒')
        print(f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
        print(f'测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.2f}%')
        print('='*70)

    print(f'\n训练完成! 最佳测试准确率: {best_accuracy:.2f}%')
    print(f'模型已保存至: {MODEL_SAVE_PATH}')


if __name__ == '__main__':
    main()
