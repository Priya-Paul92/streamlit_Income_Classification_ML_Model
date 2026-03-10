import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ───────── Page Config ─────────
st.set_page_config(
    page_title="Income Prediction App",
    page_icon="💰",
    layout="wide"
)

# ───────── Load Models & Objects ─────────
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

models = {
    "Logistic Regression": joblib.load("models/logistic_regression.pkl"),
    "Decision Tree": joblib.load("models/decision_tree.pkl"),
    "Random Forest": joblib.load("models/random_forest.pkl"),
    "SVM": joblib.load("models/svm.pkl"),
    "XGBoost": joblib.load("models/xgboost.pkl")
}

# ───────── Banner ─────────
st.image(
    "https://images.unsplash.com/photo-1554224155-8d04cb21cd6c",
    use_container_width=True
)

# ───────── Title ─────────
st.title("💰 Income Classification App")

st.markdown("""
This machine learning app predicts whether a person's income is **greater than $50K**  
or **less than or equal to $50K** based on demographic and employment features.
""")

# ───────── Sidebar Inputs ─────────
st.sidebar.header("Enter Person Details")

age = st.sidebar.slider("Age", 18, 90, 30)

workclass = st.sidebar.selectbox(
    "Workclass",
    ['Private','Self-emp-not-inc','Self-emp-inc','Federal-gov',
     'Local-gov','State-gov','Without-pay','Never-worked']
)

fnlwgt = st.sidebar.number_input("Final Weight", 0)

education = st.sidebar.selectbox(
    "Education",
    ['Bachelors','Some-college','11th','HS-grad','Prof-school',
     'Assoc-acdm','Assoc-voc','9th','7th-8th','12th','Masters',
     '1st-4th','10th','Doctorate','5th-6th','Preschool']
)

education_num = st.sidebar.slider("Education Number", 1, 16, 10)

marital_status = st.sidebar.selectbox(
    "Marital Status",
    ['Married-civ-spouse','Divorced','Never-married','Separated',
     'Widowed','Married-spouse-absent','Married-AF-spouse']
)

occupation = st.sidebar.selectbox(
    "Occupation",
    ['Tech-support','Craft-repair','Other-service','Sales',
     'Exec-managerial','Prof-specialty','Handlers-cleaners',
     'Machine-op-inspct','Adm-clerical','Farming-fishing',
     'Transport-moving','Priv-house-serv','Protective-serv',
     'Armed-Forces']
)

relationship = st.sidebar.selectbox(
    "Relationship",
    ['Wife','Own-child','Husband','Not-in-family',
     'Other-relative','Unmarried']
)

race = st.sidebar.selectbox(
    "Race",
    ['White','Asian-Pac-Islander','Amer-Indian-Eskimo','Other','Black']
)

sex = st.sidebar.selectbox("Sex", ['Male','Female'])

capital_gain = st.sidebar.number_input("Capital Gain", 0)

capital_loss = st.sidebar.number_input("Capital Loss", 0)

hours_per_week = st.sidebar.slider("Hours per week", 1, 80, 40)

native_country = st.sidebar.selectbox(
    "Native Country",
    ['United-States','Cambodia','England','Puerto-Rico','Canada',
     'Germany','Outlying-US(Guam-USVI-etc)','India','Japan','Greece',
     'South','China','Cuba','Iran','Honduras','Philippines','Italy',
     'Poland','Jamaica','Vietnam','Mexico','Portugal','Ireland',
     'France','Dominican-Republic','Laos','Ecuador','Taiwan','Haiti',
     'Columbia','Hungary','Guatemala','Nicaragua','Scotland',
     'Thailand','Yugoslavia','El-Salvador','Trinadad&Tobago','Peru',
     'Hong','Holand-Netherlands']
)

# ───────── Model Selection ─────────
st.subheader("⚙️ Choose Machine Learning Model")

model_choice = st.selectbox(
    "Select Model",
    list(models.keys())
)

# ───────── Prediction Section ─────────
st.subheader("🔍 Prediction")

if st.button("Predict Income"):

    input_data = {
        'age': age,
        'workclass': workclass,
        'fnlwgt': np.log1p(fnlwgt),
        'education': education,
        'education-num': education_num,
        'marital-status': marital_status,
        'occupation': occupation,
        'relationship': relationship,
        'race': race,
        'sex': sex,
        'capital-gain': np.log1p(capital_gain),
        'capital-loss': np.log1p(capital_loss),
        'hours-per-week': hours_per_week,
        'native-country': native_country
    }

    input_df = pd.DataFrame([input_data])

    # Apply same encoding as training
    input_df = pd.get_dummies(input_df)

    # Match training feature columns
    full_df = pd.DataFrame(columns=feature_columns)
    full_df.loc[0] = 0

    for col in input_df.columns:
        if col in full_df.columns:
            full_df[col] = input_df[col]

    # Scale numeric features
    num_cols = ['age','fnlwgt','education-num','capital-gain','capital-loss','hours-per-week']
    full_df[num_cols] = scaler.transform(full_df[num_cols])

    model = models[model_choice]

    prediction = model.predict(full_df)

    result = label_encoder.inverse_transform(prediction)

    if result[0] == ">50K":
        st.success("💵 Predicted Income: >50K")
    else:
        st.info("📉 Predicted Income: <=50K")

# ───────── Footer ─────────
st.markdown("---")
st.markdown("Built with ❤️ using **Streamlit & Machine Learning**")