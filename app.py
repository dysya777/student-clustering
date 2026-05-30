import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Настройка страницы
st.set_page_config(page_title="Аналитика студентов", layout="centered")

# Кастомный CSS для стилизации интерфейса
st.markdown("""
    <style>
    .main-title {
        font-size: 36px; font-weight: 800; padding-bottom: 10px;
        background: -webkit-linear-gradient(45deg, #4b6cb7, #182848);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .custom-card {
        background-color: #f8f9fa; padding: 20px; 
        border-radius: 12px; border-left: 5px solid #4b6cb7;
        margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# Заголовок
st.markdown('<p class="main-title"> Мониторинг успеваемости студентов</p>', unsafe_allow_html=True)
st.markdown("Разделение на группы на основе искусственного интеллекта для точечной поддержки.")

# Загрузка модели
@st.cache_resource
def load_model():
    model = joblib.load('kmeans_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

try:
    model, scaler = load_model()
except Exception as e:
    st.error(f"❌ Ошибка загрузки моделей: {e}")
    st.stop()

# Ввод данных
with st.form("student_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("Успеваемость (баллы)")
        maths_int = st.number_input("Математика (внутр.)", 0, 30, 18)
        maths_ext = st.number_input("Математика (внешн.)", 0, 70, 49)
        science_int = st.number_input("Наука (внутр.)", 0, 30, 17)
        science_ext = st.number_input("Наука (внешн.)", 0, 70, 46)
        eng_int = st.number_input("Английский (внутр.)", 0, 30, 19)
        eng_ext = st.number_input("Английский (внешн.)", 0, 70, 51)
    
    with col2:
        st.markdown("Активность")
        logins = st.number_input("Входов в систему", 0, 40, 15)
        video_rate = st.slider("Просмотр видео-лекций", 0.0, 1.0, 0.67, step=0.01)
        
        st.markdown("---")
        st.markdown("""
        **Справка по группам:**
        *  **Кластер 0:** Студенты с успеваемостью НИЖЕ СРЕДНЕГО
        *  **Кластер 1:** Студенты с успеваемостью ВЫШЕ СРЕДНЕГО
        """)

    submit_button = st.form_submit_button("Рассчитать профиль", type="primary")

# Обработка результатов
if submit_button:
    features = [[maths_int, maths_ext, science_int, science_ext, eng_int, eng_ext, logins, video_rate]]
    features_scaled = scaler.transform(features)
    cluster = model.predict(features_scaled)[0]
    
    st.markdown("Результат анализа")
    
    if cluster == 0:
        st.warning("### 📉 КЛАСТЕР 0: НИЖЕ СРЕДНЕГО")
        st.caption("Успеваемость ниже среднего, требуется дополнительное внимание.")
    else:
        st.success("### 📈 КЛАСТЕР 1: ВЫШЕ СРЕДНЕГО")
        st.caption("Хорошая успеваемость, продолжать в том же духе.")
        
    # Считаем средний балл
    avg_score = (maths_int + maths_ext + science_int + science_ext + eng_int + eng_ext) / 6
    
    # Создаем 3 колонки для метрик
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric(label="Средний балл", value=f"{avg_score:.1f}")
    with m_col2:
        st.metric(label="Просмотр видео", value=f"{video_rate*100:.0f}%")
    with m_col3:
        st.metric(label="Входов в систему", value=f"{logins}")
        
    rec_text = {
        0: "Рекомендация: Рекомендуется увеличить просмотр видеоуроков и обратиться за дополнительной поддержкой.",
        1: "Рекомендация: Программа освоена хорошо. Для улучшения результатов можно увеличить активность на платформе."
    }
    
    st.markdown(f'<div class="custom-card">{rec_text[cluster]}</div>', unsafe_allow_html=True)