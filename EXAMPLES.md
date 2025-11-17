# 📚 Приклади використання

## 🎯 Різні сценарії роботи

### 1️⃣ Швидкий тест (5 хвилин)

**Мета:** Перевірити що все працює

**Jupyter:**
```python
# У комірці "Розділ 6" змінити:
EPOCHS = 5
BATCH_SIZE = 128
```

**Python:**
```bash
python main.py --epochs 5 --batch-size 128
```

**Очікуваний результат:** Accuracy ~85-88%

---

### 2️⃣ Стандартне навчання (15-20 хвилин)

**Мета:** Отримати хороші результати з CNN

**Jupyter:**
```python
# Параметри за замовчуванням, просто запустити
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001
```

**Python:**
```bash
python main.py
```

**Очікуваний результат:** Accuracy ~93-94%

---

### 3️⃣ Глибоке навчання (30-40 хвилин)

**Мета:** Максимальна точність

**Jupyter:**
```python
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 1e-4
```

**Python:**
```bash
python main.py --epochs 50 --lr 0.0005 --weight-decay 1e-4
```

**Очікуваний результат:** Accuracy ~94-95%

---

### 4️⃣ Експеримент з регуляризацією

**Мета:** Порівняти різні рівні dropout

**Jupyter:**
```python
# Експеримент 1: Низький dropout
dropout_rate = 0.2

# Експеримент 2: Високий dropout
dropout_rate = 0.5

# Запустити кожен варіант окремо
```

**Python:**
```bash
# Низький dropout
python main.py --dropout 0.2

# Високий dropout
python main.py --dropout 0.5
```

**Що очікувати:**
- Низький dropout → вища точність, але можливе overfitting
- Високий dropout → нижча точність, але краща генералізація

---

### 5️⃣ Порівняння архітектур

**Мета:** CNN vs MLP

**Jupyter:**
```python
# Для CNN використати SimpleCNN
model = SimpleCNN(num_classes=10, dropout_rate=0.3).to(device)

# Для MLP використати SimpleMLP
from model import SimpleMLP
model = SimpleMLP(input_size=784, hidden_sizes=[256, 128],
                  num_classes=10, dropout_rate=0.3).to(device)
```

**Python:**
```bash
# CNN
python main.py --model cnn --epochs 20

# MLP
python main.py --model mlp --epochs 20
```

**Очікувані результати:**
- CNN: ~93-94% accuracy
- MLP: ~88-90% accuracy

---

### 6️⃣ Боротьба з overfitting

**Сценарій:** Модель перенавчується (val_loss > train_loss + 0.3)

**Рішення в Jupyter:**
```python
# Збільшити dropout
dropout_rate = 0.5

# Збільшити регуляризацію
WEIGHT_DECAY = 1e-4

# Додати більше аугментації
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),  # Було 10
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Новий
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
```

**Python:**
```bash
python main.py --dropout 0.5 --weight-decay 1e-4
```

---

### 7️⃣ Боротьба з underfitting

**Сценарій:** Обидві метрики низькі (< 85%)

**Рішення в Jupyter:**
```python
# Зменшити dropout
dropout_rate = 0.2

# Більше епох
EPOCHS = 50

# Вищий learning rate
LEARNING_RATE = 0.002
```

**Python:**
```bash
python main.py --dropout 0.2 --epochs 50 --lr 0.002
```

---

### 8️⃣ Швидке навчання на великому батчі

**Мета:** Прискорити навчання використовуючи GPU

**Jupyter:**
```python
BATCH_SIZE = 256  # Якщо є достатньо GPU пам'яті
LEARNING_RATE = 0.002  # Вищий LR для великих батчів
```

**Python:**
```bash
python main.py --batch-size 256 --lr 0.002
```

**Важливо:** Потрібно 8GB+ GPU пам'яті

---

### 9️⃣ Дослідження learning rate

**Мета:** Знайти оптимальний LR

**Jupyter:**
```python
# Тест 1: Низький LR
LEARNING_RATE = 0.0001

# Тест 2: Середній LR
LEARNING_RATE = 0.001

# Тест 3: Високий LR
LEARNING_RATE = 0.01
```

**Python:**
```bash
python main.py --lr 0.0001 --epochs 10
python main.py --lr 0.001 --epochs 10
python main.py --lr 0.01 --epochs 10
```

**Що шукати:**
- Низький LR → повільне навчання
- Оптимальний LR → стабільне швидке навчання
- Високий LR → нестабільні втрати

---

### 🔟 Створення ансамблю моделей

**Jupyter:**
```python
# Навчити 3 моделі з різними random seeds
for seed in [42, 123, 777]:
    torch.manual_seed(seed)
    model = SimpleCNN(num_classes=10, dropout_rate=0.3).to(device)
    # ... навчити ...
    torch.save(model.state_dict(), f'models/model_seed_{seed}.pth')

# Усереднити предикції
```

**Python:**
```bash
python main.py --seed 42
python main.py --seed 123
python main.py --seed 777
```

**Очікуваний ефект:** +0.5-1% accuracy

---

## 📊 Таблиця порівняння

| Сценарій | Epochs | Batch Size | LR | Dropout | Час | Accuracy |
|----------|--------|------------|-----|---------|-----|----------|
| Швидкий тест | 5 | 128 | 0.001 | 0.3 | 5 хв | ~88% |
| Стандартний | 20 | 64 | 0.001 | 0.3 | 15 хв | ~93% |
| Глибокий | 50 | 64 | 0.0005 | 0.3 | 40 хв | ~94% |
| Анти-overfit | 20 | 64 | 0.001 | 0.5 | 15 хв | ~92% |
| Швидкий GPU | 20 | 256 | 0.002 | 0.3 | 8 хв | ~93% |

---

## 💡 Корисні поради

### Як зрозуміти що модель навчилась?

**Добре:**
- Val loss зменшується разом з train loss
- Val accuracy зростає
- Loss gap < 0.2

**Погано (overfitting):**
- Train loss зменшується, val loss зростає
- Val accuracy падає або стагнує
- Loss gap > 0.3

**Погано (underfitting):**
- Обидві loss високі
- Accuracy < 85% на обох наборах
- Loss майже не змінюється

### Коли зупинятися?

- ✅ Early stopping спрацював (10 епох без покращення)
- ✅ Val accuracy > 93% і стабільна
- ✅ Loss gap < 0.2
- ❌ Val loss зростає 3+ епохи підряд (overfit)

### Як експериментувати ефективно?

1. **Спочатку швидкий тест** (5 епох) - перевірити що працює
2. **Базове навчання** (20 епох) - отримати baseline
3. **Тюнінг одного параметра** - змінювати по одному
4. **Фінальне навчання** - найкращі параметри на 50 епох

---

**Успішних експериментів! 🚀**
