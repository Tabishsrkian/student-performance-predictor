# Student Performance Predictor for EduQuest Coaching

## Description
This project uses machine learning to predict student academic performance based on:
- Past grades
- Attendance
- Engagement in coursework
- Study hours
- Parental education level

It helps EduQuest Coaching personalize learning interventions.

## How to Run
1. Install dependencies:
    ```
    pip install -r requirements.txt
    ```

2. Run training:
    ```
    python student_performance_predictor.py
    ```

3. Launch web app:
    ```
    streamlit run streamlit_app.py
    ```

## Files
- `student_performance_predictor.py`: Model training
- `streamlit_app.py`: Web interface
- `sample_data.csv`: Generated data
- `student_performance_model.pkl`: Saved model
