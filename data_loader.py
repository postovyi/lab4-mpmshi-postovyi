"""
Модуль для завантаження та підготовки даних
"""
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class FashionMNISTDataLoader:
    """
    Клас для завантаження та підготовки датасету FashionMNIST
    """

    # Назви класів FashionMNIST
    CLASS_NAMES = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]

    def __init__(self, data_dir='./data', batch_size=64, val_split=0.1, random_seed=42):
        """
        Ініціалізація завантажувача даних

        Args:
            data_dir: директорія для збереження даних
            batch_size: розмір батчу
            val_split: частка даних для валідації (0.1 = 10%)
            random_seed: seed для відтворюваності результатів
        """
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.val_split = val_split
        self.random_seed = random_seed

        # Налаштування трансформацій для даних
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))  # Нормалізація до [-1, 1]
        ])

        self.test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def load_data(self):
        """
        Завантаження та підготовка даних
        """
        # Завантаження повного навчального набору
        full_train_dataset = datasets.FashionMNIST(
            root=self.data_dir,
            train=True,
            download=True,
            transform=self.train_transform
        )

        # Завантаження тестового набору
        self.test_dataset = datasets.FashionMNIST(
            root=self.data_dir,
            train=False,
            download=True,
            transform=self.test_transform
        )

        # Розділення навчального набору на train і validation
        val_size = int(len(full_train_dataset) * self.val_split)
        train_size = len(full_train_dataset) - val_size

        torch.manual_seed(self.random_seed)
        self.train_dataset, val_dataset_temp = random_split(
            full_train_dataset,
            [train_size, val_size]
        )

        # Створення валідаційного набору без аугментації
        # Для цього створюємо новий dataset з test_transform
        val_dataset_full = datasets.FashionMNIST(
            root=self.data_dir,
            train=True,
            download=True,
            transform=self.test_transform
        )

        # Використовуємо ті самі індекси, що й для val_dataset_temp
        self.val_dataset = torch.utils.data.Subset(
            val_dataset_full,
            val_dataset_temp.indices
        )

        # Створення DataLoader'ів
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0  # Для Windows краще використовувати 0
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )

        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )

        return self.train_loader, self.val_loader, self.test_loader

    def get_dataset_info(self):
        """
        Отримання інформації про датасет
        """
        info = {
            'train_size': len(self.train_dataset),
            'val_size': len(self.val_dataset),
            'test_size': len(self.test_dataset),
            'num_classes': len(self.CLASS_NAMES),
            'class_names': self.CLASS_NAMES,
            'image_shape': (28, 28),
            'num_channels': 1
        }
        return info

    def get_class_distribution(self, dataset):
        """
        Отримання розподілу класів у датасеті

        Args:
            dataset: датасет для аналізу

        Returns:
            dict: словник з кількістю зразків кожного класу
        """
        if isinstance(dataset, torch.utils.data.Subset):
            labels = [dataset.dataset.targets[i] for i in dataset.indices]
        else:
            labels = dataset.targets

        labels = np.array(labels)
        unique, counts = np.unique(labels, return_counts=True)
        distribution = dict(zip(unique, counts))

        return distribution

    def visualize_samples(self, num_samples=10, save_path='plots/sample_images.png'):
        """
        Візуалізація зразків з датасету

        Args:
            num_samples: кількість зразків для відображення
            save_path: шлях для збереження зображення
        """
        # Отримуємо batch даних
        images, labels = next(iter(self.train_loader))

        # Обмежуємо кількість зразків
        images = images[:num_samples]
        labels = labels[:num_samples]

        # Створюємо subplot
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        axes = axes.ravel()

        for idx in range(num_samples):
            # Денормалізація зображення
            img = images[idx].squeeze().numpy()
            img = img * 0.5 + 0.5  # Повертаємо з [-1, 1] до [0, 1]

            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(f'{self.CLASS_NAMES[labels[idx]]}')
            axes[idx].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Зразки зображень збережено у {save_path}")

    def visualize_class_distribution(self, save_path='plots/class_distribution.png'):
        """
        Візуалізація розподілу класів

        Args:
            save_path: шлях для збереження зображення
        """
        train_dist = self.get_class_distribution(self.train_dataset)
        val_dist = self.get_class_distribution(self.val_dataset)
        test_dist = self.get_class_distribution(self.test_dataset)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        datasets_info = [
            ('Train', train_dist, axes[0]),
            ('Validation', val_dist, axes[1]),
            ('Test', test_dist, axes[2])
        ]

        for name, dist, ax in datasets_info:
            classes = [self.CLASS_NAMES[i] for i in sorted(dist.keys())]
            counts = [dist[i] for i in sorted(dist.keys())]

            bars = ax.bar(range(len(classes)), counts, color='steelblue', alpha=0.7)
            ax.set_xlabel('Класи')
            ax.set_ylabel('Кількість зразків')
            ax.set_title(f'Розподіл класів: {name}')
            ax.set_xticks(range(len(classes)))
            ax.set_xticklabels(classes, rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3)

            # Додаємо значення на стовпці
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Розподіл класів збережено у {save_path}")
