import streamlit as st
from burnout_analyzer import BurnoutMLModel
import pandas as pd

# Налаштування сторінки (вкладка в браузері)
st.set_page_config(
    page_title="Burnout Analytics System",
    page_icon="🧠",
    layout="centered"
)

# Ініціалізація моделі машинного навчання (з кешуванням, щоб не перенавчати при кожному кліку)
@st.cache_resource
def load_ml_model():
    return BurnoutMLModel()

try:
    analyzer = load_ml_model()
except Exception as e:
    st.error(f"Помилка ініціалізації моделі машинного навчання: {e}")
    st.stop()

# Головний заголовок додатка
st.title("Експертна система аналізу вигорання")
st.markdown("---")

# Блок 1: Вибір тестових даних
st.subheader("Демонстраційна вибірка (Датасет)")
employee_ids = ["-- Ввести свій текст вручну --"] + analyzer.get_employee_ids()

selected_option = st.selectbox(
    "Оберіть ID співробітника для завантаження його реального відгуку:",
    options=employee_ids
)

# Визначаємо дефолтний текст у полі залежно від вибору
if selected_option != "-- Ввести свій текст вручну --":
    default_text = analyzer.get_employee_text(selected_option)
else:
    default_text = ""

# Блок 2: Текстове поле для аналізу
st.subheader("Аналізований текст")
user_input = st.text_area(
    "Введіть або відредагуйте текст повідомлення (англійською мовою):",
    value=default_text,
    height=150,
    placeholder="Type employee feedback here to analyze..."
)

# Блок 3: Кнопка запуску та вивід результатів
if st.button("ЗАПУСТИТИ ІНТЕЛЕКТУАЛЬНИЙ АНАЛІЗ", use_container_width=True):
    if not user_input.strip():
        st.warning("Будь ласка, введіть хоча б якесь повідомлення для аналізу.")
    else:
        # Виклик моделі
        with st.spinner("Модель обробляє текст..."):
            verdict, confidence = analyzer.predict_burnout(user_input)
        
        st.markdown("### Результат розпізнавання ШІ")
        
        # Розподіл ймовірностей
        if "ВИСОКИЙ" in verdict:
            prob_burnout = confidence
            prob_normal = 100.0 - confidence
            st.error(f"**Вердикт моделі:** {verdict}")
            st.metric(label="Впевненість моделі", value=f"{confidence}%", delta="Критичний стан", delta_color="inverse")
        else:
            prob_normal = confidence
            prob_burnout = 100.0 - confidence
            st.success(f"**Вердикт моделі:** {verdict}")
            st.metric(label="Впевненість моделі", value=f"{confidence}%", delta="Норма", delta_color="normal")

        # Новий блок: Візуалізація розподілу класів
        st.markdown("#### Розподіл ймовірностей між класами")
        
        chart_data = pd.DataFrame({
            "Клас ризику": ["Низький ризик (Норма)", "Критичне вигорання"],
            "Ймовірність (%)": [prob_normal, prob_burnout]
        }).set_index("Клас ризику")
        
        st.bar_chart(chart_data, color=["#1f77b4"])