# Jupyter Notebook - Лабораторна робота 4

## 🚀 Швидкий старт

### Запуск Jupyter Notebook

```bash
# Активувати віртуальне середовище (якщо є)
venv\Scripts\activate  # Windows
# або
source venv/bin/activate  # Linux/Mac

# Запустити Jupyter
jupyter notebook
```

Потім відкрийте файл `lab4_neural_network_training.ipynb`

## 📋 Структура Notebook

Notebook містить 10 розділів з повним циклом навчання нейронної мережі:

1. **Встановлення залежностей** - перевірка та встановлення бібліотек
2. **Імпорт бібліотек** - завантаження PyTorch, NumPy, Matplotlib тощо
3. **Завантаження даних** - FashionMNIST з аугментацією
4. **Візуалізація даних** - приклади зображень та розподіл класів
5. **Створення моделі** - CNN архітектура з 1.88M параметрів
6. **Налаштування навчання** - loss, optimizer, scheduler
7. **Навчання моделі** - тренування з progress bars
8. **Оцінка на тестах** - метрики, confusion matrix
9. **Аналіз overfitting/underfitting** - діагностика моделі
10. **Висновки** - підсумки та рекомендації

## 💡 Переваги Notebook версії

✅ **Інтерактивність** - можна запускати комірки окремо
✅ **Візуалізація** - графіки відображаються одразу в notebook
✅ **Експерименти** - легко змінювати параметри та перезапускати
✅ **Документація** - markdown комірки з поясненнями
✅ **Progress bars** - `tqdm.notebook` для красивих прогрес-барів

## ⚙️ Налаштування параметрів

Основні параметри можна змінювати в комірках:

```python
# Розділ 3.2 - Параметри даних
BATCH_SIZE = 64        # Розмір батчу
VAL_SPLIT = 0.1        # Частка валідації

# Розділ 5.1 - Архітектура
dropout_rate=0.3       # Dropout для регуляризації

# Розділ 6 - Навчання
EPOCHS = 20            # Кількість епох
LEARNING_RATE = 0.001  # Learning rate
WEIGHT_DECAY = 1e-5    # L2 регуляризація
PATIENCE = 10          # Early stopping
```

## 🎯 Очікувані результати

При запуску з параметрами за замовчуванням:

- **Train Accuracy:** ~93%
- **Val Accuracy:** ~94%
- **Test Accuracy:** ~93-94%
- **Час навчання:** ~3-5 хв на GPU, ~15-20 хв на CPU

## 📊 Згенеровані файли

Після запуску всього notebook створяться файли:

```
plots/
├── sample_images.png       # Приклади зображень
├── class_distribution.png  # Розподіл класів
├── learning_curves.png     # Криві навчання
└── confusion_matrix.png    # Матриця помилок

models/
└── best_model.pth          # Найкраща модель (22MB)
```

## 🔄 Порівняння з Python скриптами

| Аспект | Notebook | Python скрипти |
|--------|----------|----------------|
| Інтерактивність | ✅ Висока | ❌ Немає |
| Візуалізація | ✅ Inline | ⚠️ Зберігається у файли |
| Експерименти | ✅ Легко | ⚠️ Потрібен перезапуск |
| Автоматизація | ❌ Складніше | ✅ Легко |
| Документація | ✅ Markdown | ⚠️ Коментарі |
| Продакшн | ❌ Не рекомендується | ✅ Ідеально |

## 💻 Використання обох підходів

**Для експериментів та навчання:**
```bash
jupyter notebook  # Відкрити lab4_neural_network_training.ipynb
```

**Для автоматичного навчання:**
```bash
python main.py --epochs 30 --batch-size 128
```

## 🐛 Troubleshooting

### Проблема: CUDA out of memory
**Рішення:** Зменшити `BATCH_SIZE` до 32 або 16

### Проблема: Повільне навчання
**Рішення:** Перевірити чи використовується GPU:
```python
print(f"Device: {device}")  # Має бути 'cuda'
```

### Проблема: Kernel died
**Рішення:** Перезапустити kernel: Kernel → Restart & Clear Output

## 📝 Корисні команди Jupyter

- **Run Cell:** `Shift + Enter`
- **Insert Cell Below:** `B`
- **Insert Cell Above:** `A`
- **Delete Cell:** `DD`
- **Change to Markdown:** `M`
- **Change to Code:** `Y`
- **Restart Kernel:** `00` (zero twice)

## 🎓 Рекомендації

1. **Спочатку запустіть всі комірки послідовно** (Cell → Run All)
2. **Потім експериментуйте** зі зміною параметрів
3. **Порівнюйте результати** різних конфігурацій
4. **Зберігайте цікаві результати** через File → Download as → HTML

## 📚 Додаткові ресурси

- [PyTorch документація](https://pytorch.org/docs/)
- [Jupyter документація](https://jupyter.org/documentation)
- [FashionMNIST dataset](https://github.com/zalandoresearch/fashion-mnist)

---

**Успішного навчання! 🚀**
