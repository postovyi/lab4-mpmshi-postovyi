# ⚡ Швидкий старт

## Варіант 1: Jupyter Notebook (Рекомендовано для навчання)

### Крок 1: Встановити Jupyter
```bash
pip install jupyter
```

### Крок 2: Запустити Jupyter
```bash
jupyter notebook
```

### Крок 3: Відкрити notebook
У браузері відкриється Jupyter. Натисніть на файл:
```
lab4_neural_network_training.ipynb
```

### Крок 4: Запустити
Натисніть: **Cell → Run All**

**Готово!** Через 3-5 хвилин (GPU) отримаєте результати з графіками прямо в notebook.

---

## Варіант 2: Python скрипт (Для автоматизації)

### Базовий запуск
```bash
python main.py
```

### З налаштуваннями
```bash
python main.py --epochs 30 --batch-size 128 --dropout 0.4
```

### Всі опції
```bash
python main.py --help
```

---

## 📊 Що отримаєте

Після навчання будуть створені:

### 📁 models/
- `best_model.pth` - навчена модель (22MB)

### 📁 plots/
- `sample_images.png` - приклади даних
- `class_distribution.png` - розподіл класів
- `learning_curves.png` - графіки навчання
- `confusion_matrix.png` - матриця помилок

### 📁 reports/
- `final_report.md` - детальний звіт
- `config.json` - параметри експерименту

---

## 🎯 Очікувані результати

✅ **Test Accuracy: ~93-94%**
✅ **Час навчання: 3-5 хв (GPU) / 15-20 хв (CPU)**
✅ **Модель добре налаштована** (без overfitting)

---

## 🔧 Налаштування параметрів

### Jupyter Notebook
Змінюйте значення в комірках:
```python
EPOCHS = 20           # Кількість епох
BATCH_SIZE = 64       # Розмір батчу
LEARNING_RATE = 0.001 # Learning rate
```

### Python скрипт
```bash
python main.py \
  --epochs 30 \
  --batch-size 128 \
  --lr 0.0005 \
  --dropout 0.4
```

---

## ❓ Що вибрати?

### Jupyter Notebook якщо:
- 📚 Вивчаєте як працює модель
- 🔬 Проводите експерименти
- 📊 Хочете бачити графіки відразу
- 🎓 Готуєте презентацію/звіт

### Python скрипт якщо:
- 🚀 Потрібно швидко навчити модель
- 🔄 Запускаєте багато експериментів
- 💻 Працюєте на віддаленому сервері
- ⚙️ Автоматизуєте процес

---

## 🐛 Швидке вирішення проблем

**CUDA out of memory?**
```python
BATCH_SIZE = 32  # Зменшити
```

**Повільно навчається?**
```bash
# Перевірити GPU
python -c "import torch; print(torch.cuda.is_available())"
```

**Jupyter не запускається?**
```bash
pip install --upgrade jupyter
```

---

**Готово! Запускайте і отримуйте результати! 🚀**
