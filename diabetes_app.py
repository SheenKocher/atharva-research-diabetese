"""Shared Streamlit interface for both entry points."""
import pickle
import streamlit as st
from diabetes_pipeline import FEATURES, LABELS, MODEL_PATH, validate_inputs


@st.cache_resource
def load_model(path, modified_ns):
    with open(path, 'rb') as file:
        return pickle.load(file)


def diabetes_predict(values):
    row = validate_inputs(values)
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    prediction = int(model.predict(row)[0])
    return 'Model prediction: positive' if prediction else 'Model prediction: negative'


def main():
    st.title('Diabetes Prediction System')
    st.caption('Research demonstration.')
    st.info('Complete all eight fields. For glucose, blood pressure, skin thickness, insulin, '
            'BMI, and pedigree function, enter 0 only for an unknown measurement; '
            'the model uses its training-set median. Zero pregnancies is a valid count.')
    st.caption('Input limits follow the supplied dataset: pregnancies 0–17, glucose 0–199, '
               'blood pressure 0–122, skin thickness 0–99, insulin 0–846, BMI 0–67.1, '
               'pedigree function 0–2.42, and age 21–81.')
    with st.form('prediction'):
        values = []
        for name, label in zip(FEATURES, LABELS):
            integer = name in ('Pregnancies', 'Age')
            values.append(st.number_input(label, value=None, step=1 if integer else 0.01,
                                          format='%d' if integer else '%.3f', key=name))
        submitted = st.form_submit_button('Predict Diabetes')
    if submitted:
        try:
            result = diabetes_predict(values)
        except ValueError as error:
            st.error(str(error))
        except (OSError, pickle.UnpicklingError):
            st.error('The prediction model could not be loaded. Please contact the app maintainer.')
        else:
            st.success(result)
