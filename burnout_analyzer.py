import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

class BurnoutMLModel:
    def __init__(self, dataset_path="synthetic-employee-dataset.json"):
        self.dataset_path = dataset_path
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.model = LogisticRegression()
        self.employees_data = {}
        self.is_trained = False
        self._load_and_train()

    def _load_and_train(self):
        """Завантаження даних та навчання ML-моделі"""
        if not os.path.exists(self.dataset_path):
            return

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        texts = []
        labels = []

        for record in data:
            emp_id = record.get("employee_id")
            text = record.get("recent_feedback", "")
            label = record.get("risk_factors_summary", "Low Risk")
            
            # Зберігаємо для інтерфейсу
            self.employees_data[emp_id] = record
            
            if text:
                texts.append(text)
                # Конвертуємо мітки у бінарний формат: 1 - високий ризик, 0 - низький
                labels.append(1 if "Severe" in label else 0)

        if len(texts) >= 2:
            X = self.vectorizer.fit_transform(texts)
            self.model.fit(X, labels)
            self.is_trained = True

    def get_employee_ids(self):
        """Повертає список ID для випадаючого списку в UI"""
        return list(self.employees_data.keys())

    def get_employee_text(self, emp_id):
        """Повертає оригінальний текст відгуку співробітника"""
        return self.employees_data.get(emp_id, {}).get("recent_feedback", "")

    def predict_burnout(self, input_text):
        """Прогнозування стану та розрахунок впевненості моделі"""
        if not self.is_trained or not input_text.strip():
            return "Невідомо", 0.0

        # Трансформація вхідного тексту у вектор
        X_input = self.vectorizer.transform([input_text])
        
        # Отримання прогнозу класу та ймовірностей
        prediction = self.model.predict(X_input)[0]
        probabilities = self.model.predict_proba(X_input)[0]
        
        # Визначаємо рівень впевненості для обраного класу
        confidence = probabilities[prediction] * 100
        
        verdict = "ВИСОКИЙ РИЗИК ВИГОРАННЯ" if prediction == 1 else "НИЗЬКИЙ РИЗИК (НОРМА)"
        return verdict, round(confidence, 2)