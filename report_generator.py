"""
Модуль для генерації підсумкового звіту
"""
import numpy as np
from datetime import datetime


class ReportGenerator:
    """
    Клас для генерації підсумкового звіту про навчання моделі
    """

    def __init__(self, dataset_info, model, history, test_results, class_names, config):
        """
        Ініціалізація генератора звітів

        Args:
            dataset_info: інформація про датасет
            model: навчена модель
            history: історія навчання
            test_results: результати на тестовому наборі
            class_names: список назв класів
            config: конфігурація експерименту
        """
        self.dataset_info = dataset_info
        self.model = model
        self.history = history
        self.test_results = test_results
        self.class_names = class_names
        self.config = config

    def analyze_overfitting(self):
        """
        Аналіз перенавчання/недонавчання

        Returns:
            dict: словник з аналізом
        """
        final_train_loss = self.history['train_loss'][-1]
        final_val_loss = self.history['val_loss'][-1]
        final_train_acc = self.history['train_acc'][-1]
        final_val_acc = self.history['val_acc'][-1]

        loss_gap = final_val_loss - final_train_loss
        acc_gap = final_train_acc - final_val_acc

        best_val_loss = min(self.history['val_loss'])
        best_val_acc = max(self.history['val_acc'])
        best_val_epoch = self.history['val_loss'].index(best_val_loss)

        # Визначення стану моделі
        if loss_gap > 0.3:
            status = "Перенавчання (Overfitting)"
            recommendations = [
                "Збільшити коефіцієнт dropout",
                "Додати більше регуляризації (weight decay)",
                "Використати більше аугментації даних",
                "Зменшити складність моделі (менше шарів/нейронів)",
                "Збільшити розмір датасету",
                "Використати early stopping (вже застосовано)"
            ]
        elif final_train_acc < 0.85 and final_val_acc < 0.85:
            status = "Недонавчання (Underfitting)"
            recommendations = [
                "Збільшити складність моделі",
                "Збільшити кількість епох навчання",
                "Зменшити регуляризацію",
                "Збільшити learning rate",
                "Покращити якість даних",
                "Додати більше ознак"
            ]
        else:
            status = "Добре налаштована модель"
            recommendations = [
                "Модель показує хороший баланс",
                "Можна спробувати тонке налаштування гіперпараметрів",
                "Розглянути ансамблі моделей для покращення результатів"
            ]

        return {
            'status': status,
            'loss_gap': loss_gap,
            'acc_gap': acc_gap,
            'final_train_loss': final_train_loss,
            'final_val_loss': final_val_loss,
            'final_train_acc': final_train_acc,
            'final_val_acc': final_val_acc,
            'best_val_loss': best_val_loss,
            'best_val_acc': best_val_acc,
            'best_val_epoch': best_val_epoch,
            'recommendations': recommendations
        }

    def get_per_class_metrics(self):
        """
        Обчислення метрик для кожного класу

        Returns:
            dict: словник з метриками для кожного класу
        """
        from sklearn.metrics import precision_recall_fscore_support

        labels = self.test_results['labels']
        predictions = self.test_results['predictions']

        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, average=None
        )

        per_class_metrics = {}
        for i, class_name in enumerate(self.class_names):
            per_class_metrics[class_name] = {
                'precision': precision[i],
                'recall': recall[i],
                'f1_score': f1[i],
                'support': support[i]
            }

        return per_class_metrics

    def generate_report(self, save_path='reports/final_report.md'):
        """
        Генерація повного звіту у форматі Markdown

        Args:
            save_path: шлях для збереження звіту
        """
        overfitting_analysis = self.analyze_overfitting()
        per_class_metrics = self.get_per_class_metrics()

        report = []

        # Заголовок
        report.append("# Звіт про навчання нейронної мережі")
        report.append(f"\n**Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.append("---\n")

        # 1. Опис завдання
        report.append("## 1. Опис завдання\n")
        report.append("**Мета:** Класифікація зображень одягу з датасету FashionMNIST\n")
        report.append(f"**Тип задачі:** Багатокласова класифікація ({self.dataset_info['num_classes']} класів)\n")
        report.append(f"**Датасет:** FashionMNIST\n")
        report.append(f"**Класи:** {', '.join(self.class_names)}\n")

        # 2. Опис даних
        report.append("\n## 2. Опис даних\n")
        report.append("### 2.1 Характеристики датасету\n")
        report.append(f"- **Навчальний набір:** {self.dataset_info['train_size']:,} зразків\n")
        report.append(f"- **Валідаційний набір:** {self.dataset_info['val_size']:,} зразків ({self.config.get('val_split', 0.1)*100:.0f}% від навчального)\n")
        report.append(f"- **Тестовий набір:** {self.dataset_info['test_size']:,} зразків\n")
        report.append(f"- **Розмір зображення:** {self.dataset_info['image_shape'][0]}x{self.dataset_info['image_shape'][1]}\n")
        report.append(f"- **Кількість каналів:** {self.dataset_info['num_channels']} (відтінки сірого)\n")

        report.append("\n### 2.2 Перетворення даних\n")
        report.append("**Для навчального набору (з аугментацією):**\n")
        report.append("1. Випадкове горизонтальне віддзеркалення (p=0.5)\n")
        report.append("2. Випадковий поворот (±10 градусів)\n")
        report.append("3. Конвертація у тензор\n")
        report.append("4. Нормалізація: mean=0.5, std=0.5 (діапазон [-1, 1])\n")

        report.append("\n**Для валідаційного та тестового наборів:**\n")
        report.append("1. Конвертація у тензор\n")
        report.append("2. Нормалізація: mean=0.5, std=0.5 (діапазон [-1, 1])\n")

        report.append("\n### 2.3 Візуалізація даних\n")
        report.append("![Зразки зображень](../plots/sample_images.png)\n")
        report.append("*Рисунок 1: Приклади зображень з навчального набору*\n")

        report.append("\n![Розподіл класів](../plots/class_distribution.png)\n")
        report.append("*Рисунок 2: Розподіл класів у навчальному, валідаційному та тестовому наборах*\n")

        # 3. Архітектура моделі
        report.append("\n## 3. Архітектура моделі\n")

        model_type = self.config.get('model', 'cnn').upper()
        report.append(f"**Тип моделі:** {model_type}\n")
        report.append(f"**Кількість параметрів:** {self.model.count_parameters():,}\n")

        if model_type == 'CNN':
            report.append("\n### Структура CNN:\n")
            report.append("**Згорткові блоки:**\n")
            report.append("1. **Блок 1:**\n")
            report.append("   - Conv2d: 1 → 32 канали (kernel=3x3, padding=1)\n")
            report.append("   - BatchNorm2d\n")
            report.append("   - ReLU\n")
            report.append("   - Conv2d: 32 → 64 канали (kernel=3x3, padding=1)\n")
            report.append("   - BatchNorm2d\n")
            report.append("   - ReLU\n")
            report.append("   - MaxPool2d (2x2)\n")
            report.append(f"   - Dropout2d (p={self.config.get('dropout', 0.3)})\n")

            report.append("\n2. **Блок 2:**\n")
            report.append("   - Conv2d: 64 → 128 канали (kernel=3x3, padding=1)\n")
            report.append("   - BatchNorm2d\n")
            report.append("   - ReLU\n")
            report.append("   - Conv2d: 128 → 128 канали (kernel=3x3, padding=1)\n")
            report.append("   - BatchNorm2d\n")
            report.append("   - ReLU\n")
            report.append("   - MaxPool2d (2x2)\n")
            report.append(f"   - Dropout2d (p={self.config.get('dropout', 0.3)})\n")

            report.append("\n**Повнозв'язні шари:**\n")
            report.append("- FC1: 128×7×7 → 256 + BatchNorm + ReLU + Dropout\n")
            report.append("- FC2: 256 → 128 + BatchNorm + ReLU + Dropout\n")
            report.append("- FC3: 128 → 10 (вихідний шар)\n")
        else:
            report.append("\n### Структура MLP:\n")
            report.append("**Повнозв'язні шари:**\n")
            report.append("- FC1: 784 → 256 + BatchNorm + ReLU + Dropout\n")
            report.append("- FC2: 256 → 128 + BatchNorm + ReLU + Dropout\n")
            report.append("- FC3: 128 → 10 (вихідний шар)\n")

        # 4. Налаштування навчання
        report.append("\n## 4. Налаштування навчання\n")
        report.append(f"- **Функція втрат:** CrossEntropyLoss\n")
        report.append(f"- **Оптимізатор:** Adam\n")
        report.append(f"- **Початковий learning rate:** {self.config.get('lr', 0.001)}\n")
        report.append(f"- **Weight decay:** {self.config.get('weight_decay', 1e-5)}\n")
        report.append(f"- **Розмір батчу:** {self.config.get('batch_size', 64)}\n")
        report.append(f"- **Кількість епох:** {len(self.history['train_loss'])}\n")
        report.append(f"- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=5)\n")
        report.append(f"- **Early stopping patience:** {self.config.get('patience', 10)}\n")
        report.append(f"- **Dropout rate:** {self.config.get('dropout', 0.3)}\n")
        report.append(f"- **Random seed:** {self.config.get('seed', 42)}\n")

        # 5. Результати навчання
        report.append("\n## 5. Результати навчання\n")

        report.append("### 5.1 Криві навчання\n")
        report.append("![Криві навчання](../plots/learning_curves.png)\n")
        report.append("*Рисунок 3: Криві втрат та точності на навчальному і валідаційному наборах*\n")

        report.append("\n### 5.2 Фінальні метрики\n")
        report.append(f"**Найкраща епоха:** {overfitting_analysis['best_val_epoch'] + 1}\n")
        report.append(f"- Val Loss: {overfitting_analysis['best_val_loss']:.4f}\n")
        report.append(f"- Val Accuracy: {overfitting_analysis['best_val_acc']:.4f}\n\n")

        report.append(f"**Остання епоха:** {len(self.history['train_loss'])}\n")
        report.append("| Набір | Loss | Accuracy |\n")
        report.append("|-------|------|----------|\n")
        report.append(f"| Train | {overfitting_analysis['final_train_loss']:.4f} | {overfitting_analysis['final_train_acc']:.4f} |\n")
        report.append(f"| Validation | {overfitting_analysis['final_val_loss']:.4f} | {overfitting_analysis['final_val_acc']:.4f} |\n")

        # 6. Оцінка на тестовому наборі
        report.append("\n## 6. Оцінка на тестовому наборі\n")

        report.append("### 6.1 Загальні метрики\n")
        report.append("| Метрика | Значення |\n")
        report.append("|---------|----------|\n")
        report.append(f"| Accuracy | {self.test_results['accuracy']:.4f} |\n")
        report.append(f"| Precision (weighted) | {self.test_results['precision']:.4f} |\n")
        report.append(f"| Recall (weighted) | {self.test_results['recall']:.4f} |\n")
        report.append(f"| F1-Score (weighted) | {self.test_results['f1_score']:.4f} |\n")

        report.append("\n### 6.2 Метрики для кожного класу\n")
        report.append("| Клас | Precision | Recall | F1-Score | Support |\n")
        report.append("|------|-----------|--------|----------|----------|\n")

        for class_name, metrics in per_class_metrics.items():
            report.append(f"| {class_name} | {metrics['precision']:.4f} | "
                         f"{metrics['recall']:.4f} | {metrics['f1_score']:.4f} | "
                         f"{int(metrics['support'])} |\n")

        report.append("\n### 6.3 Матриця помилок\n")
        report.append("![Матриця помилок](../plots/confusion_matrix.png)\n")
        report.append("*Рисунок 4: Нормалізована матриця помилок на тестовому наборі*\n")

        # 7. Аналіз перенавчання/недонавчання
        report.append("\n## 7. Аналіз перенавчання/недонавчання\n")

        report.append(f"### Діагностика: **{overfitting_analysis['status']}**\n")

        report.append("\n**Метрики для аналізу:**\n")
        report.append(f"- Loss Gap (Val - Train): {overfitting_analysis['loss_gap']:.4f}\n")
        report.append(f"- Accuracy Gap (Train - Val): {overfitting_analysis['acc_gap']:.4f}\n")

        report.append("\n**Інтерпретація:**\n")
        if overfitting_analysis['status'] == "Перенавчання (Overfitting)":
            report.append("- Валідаційні втрати значно вищі за навчальні\n")
            report.append("- Модель занадто добре запам'ятала навчальні дані\n")
            report.append("- Погана генералізація на нових даних\n")
        elif overfitting_analysis['status'] == "Недонавчання (Underfitting)":
            report.append("- Обидві метрики (train і validation) низькі\n")
            report.append("- Модель недостатньо потужна або недостатньо навчена\n")
            report.append("- Не вдається захопити патерни в даних\n")
        else:
            report.append("- Хороший баланс між навчальними та валідаційними метриками\n")
            report.append("- Модель добре генералізує на нових даних\n")
            report.append("- Оптимальне співвідношення складності та продуктивності\n")

        report.append("\n**Рекомендації:**\n")
        for i, rec in enumerate(overfitting_analysis['recommendations'], 1):
            report.append(f"{i}. {rec}\n")

        # 8. Висновки
        report.append("\n## 8. Висновки\n")

        report.append(f"1. **Модель успішно навчена** для класифікації зображень FashionMNIST з точністю "
                     f"**{self.test_results['accuracy']:.2%}** на тестовому наборі.\n\n")

        report.append(f"2. **Використана архітектура {model_type}** показала {overfitting_analysis['status'].lower()}. "
                     f"Loss gap = {overfitting_analysis['loss_gap']:.4f}.\n\n")

        report.append("3. **Застосовані техніки:**\n")
        report.append("   - Аугментація даних (horizontal flip, rotation)\n")
        report.append("   - Batch Normalization для стабілізації навчання\n")
        report.append("   - Dropout для регуляризації\n")
        report.append("   - ReduceLROnPlateau для адаптивного learning rate\n")
        report.append("   - Early stopping для запобігання перенавчанню\n\n")

        # Найкращі та найгірші класи
        sorted_classes = sorted(per_class_metrics.items(),
                              key=lambda x: x[1]['f1_score'], reverse=True)
        best_class = sorted_classes[0]
        worst_class = sorted_classes[-1]

        report.append(f"4. **Найкраща класифікація:** {best_class[0]} "
                     f"(F1-Score: {best_class[1]['f1_score']:.4f})\n\n")
        report.append(f"5. **Найгірша класифікація:** {worst_class[0]} "
                     f"(F1-Score: {worst_class[1]['f1_score']:.4f})\n\n")

        report.append("6. **Практичне застосування:** Модель може бути використана для автоматичної "
                     "класифікації одягу в інтернет-магазинах, системах рекомендацій та каталогізації.\n")

        # Збереження звіту
        report_text = ''.join(report)

        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(f"\nПідсумковий звіт збережено у {save_path}")
        print(f"Розмір звіту: {len(report_text)} символів")
