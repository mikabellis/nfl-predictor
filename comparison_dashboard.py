import streamlit as st
from model_comparison import compare_models

@st.cache_data(show_spinner='Tuning NFL models with walk-forward validation...')
def get_comparison():
    return compare_models()

def show_model_comparison():
    st.subheader('Model Comparison & Walk-Forward Tuning')
    st.caption('Each candidate is trained on seasons before 2023 and 2024 respectively. The best validation Brier score selects the live model. 2025 is evaluated afterward.')
    try:
        results,selected=get_comparison()
    except Exception as error:
        st.error(f'Comparison unavailable: {error}')
        return
    st.success(f'Model selected using 2023–2024 validation: {selected}')
    display=results.copy()
    for col in ('Validation Accuracy','2025 Accuracy'):
        display[col]=display[col].map(lambda x:f'{x:.1%}')
    for col in ('Validation Brier','Validation Log Loss','2025 Brier','2025 Log Loss'):
        display[col]=display[col].map(lambda x:f'{x:.4f}')
    st.dataframe(display,hide_index=True,use_container_width=True)
    st.bar_chart(results.set_index('Model')['2025 Accuracy']*100)
    st.caption('The live predictor now uses the validation-selected model. 2025 is not used for selecting hyperparameters. Lower Brier and log loss are better.')
