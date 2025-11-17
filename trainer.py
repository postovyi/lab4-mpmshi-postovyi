"""
Модуль для навчання та оцінки моделі
"""
import torch
import torch.nn as nn
from tqdm import tqdm
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class Trainer:
    """
    Клас для навчання та оцінки нейронної мережі
    """

    def __init__(self, model, train_loader, val_loader, criterion, optimizer, device, scheduler=None):
        """
        Ініціалізація тренера

        Args:
            model: модель нейронної мережі
            train_loader: DataLoader для навчальних даних
            val_loader: DataLoader для валідаційних даних
            criterion: функція втрат
            optimizer: оптимізатор
            device: пристрій для обчислень (CPU/GPU)
            scheduler: планувальник learning rate (опціонально)
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler

        # Історія навчання
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }

    def train_epoch(self):
        """
        Навчання моделі на одній епосі

        Returns:
            tuple: (середні втрати, точність)
        """
        self.model.train()
        running_loss = 0.0
        all_predictions = []
        all_labels = []

        # Прогрес-бар
        pbar = tqdm(self.train_loader, desc='Training', leave=False)

        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)

            # Обнулення градієнтів
            self.optimizer.zero_grad()

            # Прямий прохід
            output = self.model(data)
            loss = self.criterion(output, target)

            # Зворотний прохід
            loss.backward()
            self.optimizer.step()

            # Статистика
            running_loss += loss.item()
            predictions = output.argmax(dim=1).cpu().numpy()
            all_predictions.extend(predictions)
            all_labels.extend(target.cpu().numpy())

            # Оновлення прогрес-бару
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Обчислення середніх метрик
        avg_loss = running_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_predictions)

        return avg_loss, accuracy

    def validate_epoch(self):
        """
        Валідація моделі

        Returns:
            tuple: (середні втрати, точність)
        """
        self.model.eval()
        running_loss = 0.0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation', leave=False)

            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)

                # Прямий прохід
                output = self.model(data)
                loss = self.criterion(output, target)

                # Статистика
                running_loss += loss.item()
                predictions = output.argmax(dim=1).cpu().numpy()
                all_predictions.extend(predictions)
                all_labels.extend(target.cpu().numpy())

                # Оновлення прогрес-бару
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Обчислення середніх метрик
        avg_loss = running_loss / len(self.val_loader)
        accuracy = accuracy_score(all_labels, all_predictions)

        return avg_loss, accuracy

    def train(self, num_epochs, save_path='best_model.pth', early_stopping_patience=10):
        """
        Повний цикл навчання моделі

        Args:
            num_epochs: кількість епох
            save_path: шлях для збереження найкращої моделі
            early_stopping_patience: кількість епох без покращення для early stopping

        Returns:
            dict: історія навчання
        """
        best_val_loss = float('inf')
        patience_counter = 0

        print(f"Початок навчання на {self.device}")
        print(f"Кількість параметрів моделі: {self.model.count_parameters():,}")
        print("-" * 70)

        start_time = time.time()

        for epoch in range(num_epochs):
            epoch_start_time = time.time()

            # Навчання
            train_loss, train_acc = self.train_epoch()

            # Валідація
            val_loss, val_acc = self.validate_epoch()

            # Оновлення learning rate
            if self.scheduler is not None:
                self.scheduler.step(val_loss)
                current_lr = self.optimizer.param_groups[0]['lr']
            else:
                current_lr = self.optimizer.param_groups[0]['lr']

            # Збереження історії
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)

            # Час епохи
            epoch_time = time.time() - epoch_start_time

            # Виведення статистики
            print(f"Epoch [{epoch+1}/{num_epochs}] - {epoch_time:.2f}s")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            print(f"  LR: {current_lr:.6f}")

            # Збереження найкращої моделі
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                }, save_path)
                print(f"  *** Модель збережено (val_loss покращилася) ***")
            else:
                patience_counter += 1

            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping на епосі {epoch+1}")
                break

            print("-" * 70)

        total_time = time.time() - start_time
        print(f"\nЗагальний час навчання: {total_time:.2f}s")

        return self.history

    def evaluate(self, test_loader, class_names):
        """
        Детальна оцінка моделі на тестовому наборі

        Args:
            test_loader: DataLoader для тестових даних
            class_names: список назв класів

        Returns:
            dict: словник з метриками
        """
        self.model.eval()
        all_predictions = []
        all_labels = []

        print("\nОцінка моделі на тестовому наборі...")

        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='Testing'):
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                predictions = output.argmax(dim=1).cpu().numpy()
                all_predictions.extend(predictions)
                all_labels.extend(target.cpu().numpy())

        # Обчислення метрик
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)

        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'predictions': all_predictions,
            'labels': all_labels
        }

        print(f"\nРезультати на тестовому наборі:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")

        return results

    def plot_learning_curves(self, save_path='plots/learning_curves.png'):
        """
        Візуалізація кривих навчання

        Args:
            save_path: шлях для збереження зображення
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        epochs = range(1, len(self.history['train_loss']) + 1)

        # Loss curves
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-o', label='Train Loss', linewidth=2, markersize=4)
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-s', label='Val Loss', linewidth=2, markersize=4)
        axes[0, 0].set_xlabel('Епоха')
        axes[0, 0].set_ylabel('Втрати (Loss)')
        axes[0, 0].set_title('Криві втрат')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Accuracy curves
        axes[0, 1].plot(epochs, self.history['train_acc'], 'b-o', label='Train Accuracy', linewidth=2, markersize=4)
        axes[0, 1].plot(epochs, self.history['val_acc'], 'r-s', label='Val Accuracy', linewidth=2, markersize=4)
        axes[0, 1].set_xlabel('Епоха')
        axes[0, 1].set_ylabel('Точність (Accuracy)')
        axes[0, 1].set_title('Криві точності')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Learning rate
        axes[1, 0].plot(epochs, self.history['learning_rates'], 'g-o', linewidth=2, markersize=4)
        axes[1, 0].set_xlabel('Епоха')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Зміна Learning Rate')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_yscale('log')

        # Loss difference (overfitting indicator)
        loss_diff = np.array(self.history['val_loss']) - np.array(self.history['train_loss'])
        axes[1, 1].plot(epochs, loss_diff, 'm-o', linewidth=2, markersize=4)
        axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        axes[1, 1].set_xlabel('Епоха')
        axes[1, 1].set_ylabel('Val Loss - Train Loss')
        axes[1, 1].set_title('Індикатор перенавчання')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"\nКриві навчання збережено у {save_path}")

    def plot_confusion_matrix(self, cm, class_names, save_path='plots/confusion_matrix.png'):
        """
        Візуалізація матриці помилок

        Args:
            cm: матриця помилок
            class_names: список назв класів
            save_path: шлях для збереження зображення
        """
        plt.figure(figsize=(12, 10))

        # Нормалізована матриця помилок
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Частка'})

        plt.xlabel('Передбачений клас')
        plt.ylabel('Справжній клас')
        plt.title('Нормалізована матриця помилок')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Матрицю помилок збережено у {save_path}")
