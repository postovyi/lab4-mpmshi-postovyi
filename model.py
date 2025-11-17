"""
Модуль з архітектурою нейронної мережі
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    Згорткова нейронна мережа для класифікації зображень FashionMNIST

    Архітектура:
    - 2 згорткових блоки (Conv2d + ReLU + MaxPool + Dropout)
    - 3 повнозв'язних шари з dropout для регуляризації
    """

    def __init__(self, num_classes=10, dropout_rate=0.3):
        super(SimpleCNN, self).__init__()

        # Перший згортковий блок
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout2d(p=dropout_rate)

        # Другий згортковий блок
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout2d(p=dropout_rate)

        # Повнозв'язні шари
        # Після двох MaxPool (2x2) розмір: 28 -> 14 -> 7
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.bn5 = nn.BatchNorm1d(256)
        self.dropout3 = nn.Dropout(p=dropout_rate)

        self.fc2 = nn.Linear(256, 128)
        self.bn6 = nn.BatchNorm1d(128)
        self.dropout4 = nn.Dropout(p=dropout_rate)

        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Перший згортковий блок
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        # Другий згортковий блок
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)

        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # Повнозв'язні шари
        x = self.fc1(x)
        x = self.bn5(x)
        x = F.relu(x)
        x = self.dropout3(x)

        x = self.fc2(x)
        x = self.bn6(x)
        x = F.relu(x)
        x = self.dropout4(x)

        x = self.fc3(x)

        return x

    def count_parameters(self):
        """Підрахунок кількості параметрів моделі"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SimpleMLP(nn.Module):
    """
    Багатошаровий перцептрон для класифікації

    Архітектура:
    - 3 повнозв'язних шари з dropout
    """

    def __init__(self, input_size=784, hidden_sizes=[256, 128], num_classes=10, dropout_rate=0.3):
        super(SimpleMLP, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_sizes[0])
        self.bn1 = nn.BatchNorm1d(hidden_sizes[0])
        self.dropout1 = nn.Dropout(p=dropout_rate)

        self.fc2 = nn.Linear(hidden_sizes[0], hidden_sizes[1])
        self.bn2 = nn.BatchNorm1d(hidden_sizes[1])
        self.dropout2 = nn.Dropout(p=dropout_rate)

        self.fc3 = nn.Linear(hidden_sizes[1], num_classes)

    def forward(self, x):
        # Flatten вхідних даних
        x = x.view(x.size(0), -1)

        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)

        return x

    def count_parameters(self):
        """Підрахунок кількості параметрів моделі"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
