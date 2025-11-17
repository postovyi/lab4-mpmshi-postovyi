# Лабораторна робота 4: Навчання нейронних мереж

## Опис проєкту

Проєкт демонструє повний цикл навчання нейронної мережі для задачі класифікації зображень на датасеті FashionMNIST:

- Завантаження та підготовка даних з аугментацією
- Побудова CNN (Convolutional Neural Network) або MLP (Multi-Layer Perceptron)
- Налаштування функції втрат, оптимізатора та метрик
- Навчання з відстеженням метрик на train/validation наборах
- Аналіз learning curves для виявлення overfitting/underfitting
- Генерація детального звіту про результати

## Датасет: FashionMNIST

FashionMNIST - датасет зображень одягу розміром 28x28 пікселів (відтінки сірого):

**10 класів:**
- T-shirt/top (футболка/топ)
- Trouser (штани)
- Pullover (пуловер)
- Dress (сукня)
- Coat (пальто)
- Sandal (сандалі)
- Shirt (сорочка)
- Sneaker (кросівки)
- Bag (сумка)
- Ankle boot (черевики)

**Розміри:**
- Навчальний набір: 60,000 зображень (54,000 train + 6,000 validation)
- Тестовий набір: 10,000 зображень

## 🚀 Швидкий старт

### Варіант 1: Jupyter Notebook (Рекомендовано)
```bash
jupyter notebook
# Відкрити: lab4_neural_network_training.ipynb
# Натиснути: Cell → Run All
```

### Варіант 2: Python скрипт
```bash
python main.py
```

📖 **Детальні інструкції:** [QUICKSTART.md](QUICKSTART.md)

## Структура проєкту

```
lab4-mpmshi-postovyi/
│
├── lab4_neural_network_training.ipynb  # 🎯 Jupyter Notebook (РЕКОМЕНДОВАНО)
│
├── model.py                 # Архітектури моделей (CNN, MLP)
├── data_loader.py          # Завантаження та підготовка даних
├── trainer.py              # Навчання та оцінка моделі
├── report_generator.py     # Генерація звіту
├── main.py                 # Головний скрипт
│
├── requirements.txt        # Залежності
├── README.md              # Документація
├── NOTEBOOK_README.md     # Інструкції для Jupyter
├── QUICKSTART.md          # Швидкий старт
│
├── data/                  # Датасет (завантажується автоматично)
├── models/                # Збережені моделі
├── plots/                 # Графіки та візуалізації
└── reports/               # Згенеровані звіти
```

## Встановлення

### 1. Клонування репозиторію

```bash
git clone <repository-url>
cd lab4-mpmshi-postovyi
```

### 2. Створення віртуального середовища

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Встановлення залежностей

```bash
pip install -r requirements.txt
```

## Використання

### 📓 Jupyter Notebook (Рекомендовано для навчання)

```bash
# Встановити Jupyter (якщо ще не встановлено)
pip install jupyter

# Запустити Jupyter
jupyter notebook

# Відкрити lab4_neural_network_training.ipynb
# Натиснути: Cell → Run All
```

**Переваги Notebook:**
- ✅ Інтерактивність - запуск комірок окремо
- ✅ Inline графіки - результати відразу в notebook
- ✅ Експерименти - легко змінювати параметри
- ✅ Документація - markdown з поясненнями

📖 **Детальна інструкція:** [NOTEBOOK_README.md](NOTEBOOK_README.md)

### 🐍 Python Скрипт (Для автоматизації)

**Базовий запуск з CNN:**

```bash
python main.py
```

**Запуск з MLP:**

```bash
python main.py --model mlp
```

**Налаштування гіперпараметрів:**

```bash
python main.py --model cnn --epochs 50 --batch-size 128 --lr 0.001 --dropout 0.3
```

## Параметри командного рядка

| Параметр | Опис | За замовчуванням |
|----------|------|------------------|
| `--model` | Тип моделі: `cnn` або `mlp` | `cnn` |
| `--epochs` | Кількість епох навчання | `30` |
| `--batch-size` | Розмір батчу | `64` |
| `--lr` | Початковий learning rate | `0.001` |
| `--dropout` | Коефіцієнт dropout | `0.3` |
| `--weight-decay` | Weight decay для регуляризації | `1e-5` |
| `--patience` | Early stopping patience | `10` |
| `--seed` | Random seed | `42` |

## Приклади використання

### 1. Швидке навчання для тестування

```bash
python main.py --epochs 10 --batch-size 128
```

### 2. Глибоке навчання з регуляризацією

```bash
python main.py --epochs 50 --dropout 0.5 --weight-decay 1e-4
```

### 3. Експеримент з різними архітектурами

```bash
# CNN (краще для зображень)
python main.py --model cnn --epochs 30

# MLP (простіша модель)
python main.py --model mlp --epochs 30
```

## Архітектура моделей

### CNN (Convolutional Neural Network)

**Параметрів: ~350,000**

```
Згорткові блоки:
├── Block 1: Conv(1→32) → BN → ReLU → Conv(32→64) → BN → ReLU → MaxPool → Dropout
└── Block 2: Conv(64→128) → BN → ReLU → Conv(128→128) → BN → ReLU → MaxPool → Dropout

Повнозв'язні шари:
├── FC1: 6272 → 256 + BN + ReLU + Dropout
├── FC2: 256 → 128 + BN + ReLU + Dropout
└── FC3: 128 → 10
```

### MLP (Multi-Layer Perceptron)

**Параметрів: ~230,000**

```
├── FC1: 784 → 256 + BN + ReLU + Dropout
├── FC2: 256 → 128 + BN + ReLU + Dropout
└── FC3: 128 → 10
```

## Використані техніки

### 1. Аугментація даних (тільки для train)
- Випадкове горизонтальне віддзеркалення (p=0.5)
- Випадковий поворот (±10°)

### 2. Регуляризація
- Dropout (0.3 за замовчуванням)
- Weight decay (L2 regularization)
- Batch Normalization

### 3. Оптимізація навчання
- Adam optimizer
- ReduceLROnPlateau scheduler
- Early stopping

### 4. Нормалізація
- Min-max normalization до діапазону [-1, 1]

## Результати

### Очікувані метрики з CNN:

- **Train Accuracy:** ~92-95%
- **Validation Accuracy:** ~90-92%
- **Test Accuracy:** ~90-92%

### Згенеровані файли:

1. **models/best_model.pth** - найкраща модель
2. **plots/sample_images.png** - приклади зображень
3. **plots/class_distribution.png** - розподіл класів
4. **plots/learning_curves.png** - криві навчання
5. **plots/confusion_matrix.png** - матриця помилок
6. **reports/final_report.md** - детальний звіт
7. **reports/config.json** - конфігурація експерименту

## Аналіз перенавчання/недонавчання

Програма автоматично аналізує:

### Перенавчання (Overfitting)
**Ознаки:**
- Loss gap (val_loss - train_loss) > 0.3
- Val accuracy значно нижча за train accuracy

**Рекомендації:**
- Збільшити dropout
- Додати регуляризацію
- Більше аугментації
- Зменшити складність моделі

### Недонавчання (Underfitting)
**Ознаки:**
- Train accuracy < 85% AND val accuracy < 85%
- Обидві метрики низькі

**Рекомендації:**
- Збільшити складність моделі
- Більше епох
- Зменшити регуляризацію
- Вищий learning rate

## Вимоги

- Python 3.8+
- PyTorch 2.0+
- CUDA (опціонально, для GPU)

## Автор

Лабораторна робота виконана в рамках курсу з машинного навчання.

## Ліцензія

MIT License
