"""
Головний модуль для навчання моделі класифікації FashionMNIST

Лабораторна робота 4: Навчання нейронних мереж
"""
import sys
import io

# Налаштування кодування для Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import argparse
import json
from datetime import datetime

from model import SimpleCNN, SimpleMLP
from data_loader import FashionMNISTDataLoader
from trainer import Trainer
from report_generator import ReportGenerator


def setup_directories():
    """Створення необхідних директорій"""
    os.makedirs('data', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)


def get_device():
    """Визначення доступного пристрою для обчислень"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Використовується GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Використовується CPU")
    return device


def save_config(args, save_path='reports/config.json'):
    """
    Збереження конфігурації експерименту

    Args:
        args: аргументи командного рядка
        save_path: шлях для збереження конфігурації
    """
    config = {
        'model_type': args.model,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'dropout_rate': args.dropout,
        'weight_decay': args.weight_decay,
        'optimizer': 'Adam',
        'scheduler': 'ReduceLROnPlateau',
        'val_split': 0.1,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print(f"\nКонфігурацію збережено у {save_path}")


def main(args):
    """
    Головна функція для навчання моделі

    Args:
        args: аргументи командного рядка
    """
    print("=" * 70)
    print("Лабораторна робота 4: Навчання нейронних мереж")
    print("Датасет: FashionMNIST")
    print("=" * 70)

    # Створення директорій
    setup_directories()

    # Визначення пристрою
    device = get_device()

    # Відтворюваність результатів
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # 1. Завантаження даних
    print("\n" + "=" * 70)
    print("1. ЗАВАНТАЖЕННЯ ТА ПІДГОТОВКА ДАНИХ")
    print("=" * 70)

    data_loader = FashionMNISTDataLoader(
        data_dir='./data',
        batch_size=args.batch_size,
        val_split=0.1,
        random_seed=args.seed
    )

    train_loader, val_loader, test_loader = data_loader.load_data()

    # Інформація про датасет
    dataset_info = data_loader.get_dataset_info()
    print(f"\nІнформація про датасет:")
    print(f"  Навчальний набір: {dataset_info['train_size']} зразків")
    print(f"  Валідаційний набір: {dataset_info['val_size']} зразків")
    print(f"  Тестовий набір: {dataset_info['test_size']} зразків")
    print(f"  Кількість класів: {dataset_info['num_classes']}")
    print(f"  Розмір зображення: {dataset_info['image_shape']}")

    # Візуалізація даних
    print("\nВізуалізація даних...")
    data_loader.visualize_samples(num_samples=10, save_path='plots/sample_images.png')
    data_loader.visualize_class_distribution(save_path='plots/class_distribution.png')

    # 2. Створення моделі
    print("\n" + "=" * 70)
    print("2. СТВОРЕННЯ МОДЕЛІ")
    print("=" * 70)

    if args.model == 'cnn':
        model = SimpleCNN(num_classes=10, dropout_rate=args.dropout)
        print("Обрано архітектуру: CNN (Convolutional Neural Network)")
    else:
        model = SimpleMLP(input_size=784, hidden_sizes=[256, 128],
                         num_classes=10, dropout_rate=args.dropout)
        print("Обрано архітектуру: MLP (Multi-Layer Perceptron)")

    print(f"\nАрхітектура моделі:")
    print(model)

    # 3. Налаштування навчання
    print("\n" + "=" * 70)
    print("3. НАЛАШТУВАННЯ НАВЧАННЯ")
    print("=" * 70)

    # Функція втрат
    criterion = nn.CrossEntropyLoss()
    print(f"Функція втрат: CrossEntropyLoss")

    # Оптимізатор
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    print(f"Оптимізатор: Adam")
    print(f"  Learning rate: {args.lr}")
    print(f"  Weight decay: {args.weight_decay}")

    # Планувальник learning rate
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )
    print(f"Планувальник: ReduceLROnPlateau")
    print(f"  Factor: 0.5, Patience: 5")

    # Збереження конфігурації
    save_config(args)

    # 4. Навчання моделі
    print("\n" + "=" * 70)
    print("4. НАВЧАННЯ МОДЕЛІ")
    print("=" * 70)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler
    )

    # Запуск навчання
    history = trainer.train(
        num_epochs=args.epochs,
        save_path='models/best_model.pth',
        early_stopping_patience=args.patience
    )

    # 5. Візуалізація результатів навчання
    print("\n" + "=" * 70)
    print("5. ВІЗУАЛІЗАЦІЯ РЕЗУЛЬТАТІВ НАВЧАННЯ")
    print("=" * 70)

    trainer.plot_learning_curves(save_path='plots/learning_curves.png')

    # 6. Оцінка на тестовому наборі
    print("\n" + "=" * 70)
    print("6. ОЦІНКА НА ТЕСТОВОМУ НАБОРІ")
    print("=" * 70)

    # Завантаження найкращої моделі
    checkpoint = torch.load('models/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Завантажено найкращу модель з епохи {checkpoint['epoch'] + 1}")

    # Оцінка
    results = trainer.evaluate(test_loader, data_loader.CLASS_NAMES)

    # Візуалізація матриці помилок
    trainer.plot_confusion_matrix(
        results['confusion_matrix'],
        data_loader.CLASS_NAMES,
        save_path='plots/confusion_matrix.png'
    )

    # 7. Аналіз перенавчання/недонавчання
    print("\n" + "=" * 70)
    print("7. АНАЛІЗ ПЕРЕНАВЧАННЯ/НЕДОНАВЧАННЯ")
    print("=" * 70)

    final_train_loss = history['train_loss'][-1]
    final_val_loss = history['val_loss'][-1]
    final_train_acc = history['train_acc'][-1]
    final_val_acc = history['val_acc'][-1]

    loss_gap = final_val_loss - final_train_loss
    acc_gap = final_train_acc - final_val_acc

    print(f"\nФінальні метрики:")
    print(f"  Train Loss: {final_train_loss:.4f} | Val Loss: {final_val_loss:.4f}")
    print(f"  Train Acc:  {final_train_acc:.4f} | Val Acc:  {final_val_acc:.4f}")
    print(f"\nРізниця (Gap):")
    print(f"  Loss Gap: {loss_gap:.4f}")
    print(f"  Accuracy Gap: {acc_gap:.4f}")

    # Діагностика
    print(f"\nДіагностика:")
    if loss_gap > 0.3:
        print("  ⚠ ПЕРЕНАВЧАННЯ (Overfitting): валідаційні втрати значно вищі за навчальні")
        print("  Рекомендації:")
        print("    - Збільшити dropout")
        print("    - Додати регуляризацію")
        print("    - Збільшити аугментацію даних")
        print("    - Зменшити складність моделі")
    elif final_train_acc < 0.85 and final_val_acc < 0.85:
        print("  ⚠ НЕДОНАВЧАННЯ (Underfitting): обидві метрики низькі")
        print("  Рекомендації:")
        print("    - Збільшити складність моделі")
        print("    - Збільшити кількість епох")
        print("    - Зменшити регуляризацію")
        print("    - Збільшити learning rate")
    else:
        print("  ✓ ДОБРЕ НАЛАШТОВАНА МОДЕЛЬ: баланс між перенавчанням та недонавчанням")

    # 8. Генерація звіту
    print("\n" + "=" * 70)
    print("8. ГЕНЕРАЦІЯ ЗВІТУ")
    print("=" * 70)

    report_gen = ReportGenerator(
        dataset_info=dataset_info,
        model=model,
        history=history,
        test_results=results,
        class_names=data_loader.CLASS_NAMES,
        config=vars(args)
    )

    report_gen.generate_report(save_path='reports/final_report.md')

    print("\n" + "=" * 70)
    print("ЗАВЕРШЕНО!")
    print("=" * 70)
    print(f"\nРезультати збережено у директоріях:")
    print(f"  models/     - збережена модель")
    print(f"  plots/      - графіки та візуалізації")
    print(f"  reports/    - детальний звіт")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Навчання моделі для класифікації FashionMNIST')

    # Параметри моделі
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'mlp'],
                       help='Тип моделі: cnn або mlp (за замовчуванням: cnn)')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Коефіцієнт dropout (за замовчуванням: 0.3)')

    # Параметри навчання
    parser.add_argument('--epochs', type=int, default=30,
                       help='Кількість епох навчання (за замовчуванням: 30)')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Розмір батчу (за замовчуванням: 64)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Початковий learning rate (за замовчуванням: 0.001)')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                       help='Weight decay для регуляризації (за замовчуванням: 1e-5)')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience (за замовчуванням: 10)')

    # Інші параметри
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed для відтворюваності (за замовчуванням: 42)')

    args = parser.parse_args()
    main(args)
