import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="💰 Income Classifier",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #f093fb, #f5576c, #4facfe, #00f2fe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 42px;
        font-weight: 700;
        text-align: center;
    }
    .sub-header {
        text-align: center;
        color: #888;
        font-size: 16px;
        margin-top: -10px;
        margin-bottom: 20px;
    }
    .card {
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 20px rgba(102,126,234,0.4);
    }
    .card h2 { font-size: 32px; margin: 0; font-weight: 700; }
    .card p  { margin: 4px 0 0; font-size: 13px; opacity: 0.85; }
    .card-green  { background: linear-gradient(135deg, #11998e, #38ef7d); box-shadow: 0 4px 20px rgba(17,153,142,0.4); }
    .card-orange { background: linear-gradient(135deg, #f7971e, #ffd200); box-shadow: 0 4px 20px rgba(247,151,30,0.4); }
    .card-pink   { background: linear-gradient(135deg, #f093fb, #f5576c); box-shadow: 0 4px 20px rgba(240,147,251,0.4); }
    .card-blue   { background: linear-gradient(135deg, #4facfe, #00f2fe); box-shadow: 0 4px 20px rgba(79,172,254,0.4); }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px; background: #f8f9ff; padding: 8px; border-radius: 14px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px; padding: 8px 22px; font-weight: 600; font-size: 14px; color: #666;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #f093fb, #f5576c);
        color: white; border: none; border-radius: 12px;
        font-weight: 700; font-size: 16px; padding: 12px 28px; width: 100%;
    }
    .stButton > button:hover { opacity: 0.88; transform: translateY(-2px); }

    .result-high {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        border-radius: 16px; padding: 24px; text-align: center;
        color: white; font-size: 26px; font-weight: 700;
        box-shadow: 0 6px 24px rgba(56,239,125,0.4);
    }
    .result-low {
        background: linear-gradient(135deg, #f093fb, #f5576c);
        border-radius: 16px; padding: 24px; text-align: center;
        color: white; font-size: 26px; font-weight: 700;
        box-shadow: 0 6px 24px rgba(245,87,108,0.4);
    }
    .info-box {
        background: #f0f4ff; border-left: 5px solid #667eea;
        border-radius: 0 12px 12px 0; padding: 14px 18px;
        color: #444; font-size: 14px; margin: 10px 0;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e, #16213e, #0f3460);
    }
    section[data-testid="stSidebar"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💰 Income Classifier")
    st.markdown("---")
    uploaded_file = st.file_uploader("📁 Upload Dataset (CSV)", type=["csv"])
    st.markdown("**Expected:** `income_evaluation.csv`")
    st.markdown("---")
    st.markdown("### 🗂️ App Sections")
    st.markdown("📊 **Tab 1** — Data Overview")
    st.markdown("📈 **Tab 2** — EDA & Visualizations")
    st.markdown("🤖 **Tab 3** — Model Comparison")
    st.markdown("🔮 **Tab 4** — Predict Income")
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("Uses the **UCI Adult Income** dataset to predict whether a person earns **>50K or ≤50K** per year.")

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown("<div class='main-header'>💰 Income Classification App</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>End-to-End ML Pipeline · EDA · Model Comparison · Live Prediction</div>", unsafe_allow_html=True)
st.markdown("---")

# ─── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()
    return df

if not uploaded_file:
    st.markdown("<div class='info-box'>👆 Upload <b>income_evaluation.csv</b> from the sidebar to get started.</div>", unsafe_allow_html=True)
    st.stop()

df = load_data(uploaded_file)

# ─── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    model_files = {
        "Logistic Regression": "models/logistic_regression.pkl",
        "Decision Tree":       "models/decision_tree.pkl",
        "Random Forest":       "models/random_forest.pkl",
        "SVM":                 "models/svm.pkl",
        "XGBoost":             "models/xgboost.pkl",
    }
    models = {name: joblib.load(path) for name, path in model_files.items() if os.path.exists(path)}
    scaler    = joblib.load("models/scaler.pkl")           if os.path.exists("models/scaler.pkl")           else None
    le        = joblib.load("models/label_encoder.pkl")    if os.path.exists("models/label_encoder.pkl")    else None
    feat_cols = joblib.load("models/feature_columns.pkl")  if os.path.exists("models/feature_columns.pkl")  else None
    return models, scaler, le, feat_cols

models_loaded, scaler, le, feat_cols = load_models()
models_available = len(models_loaded) > 0

if not models_available:
    st.warning("⚠️ No trained models found. Please run `python train.py` first to generate `.pkl` files in the `models/` folder.")

# ─── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Data Overview",
    "📈 EDA & Visualizations",
    "🤖 Model Comparison",
    "🔮 Predict Income"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Data Overview
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("## 📊 Data Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='card'><h2>{df.shape[0]:,}</h2><p>Total Rows</p></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='card card-green'><h2>{df.shape[1]}</h2><p>Columns</p></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='card card-orange'><h2>{df.isnull().sum().sum()}</h2><p>Missing Values</p></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='card card-pink'><h2>{df_raw.duplicated().sum() if 'df_raw' in dir() else '—'}</h2><p>Duplicates Removed</p></div>", unsafe_allow_html=True)

    st.markdown("### 🔍 Sample Data")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 📋 Column Info")
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null": df.notnull().sum().values,
            "Nulls": df.isnull().sum().values,
            "Unique": df.nunique().values
        })
        st.dataframe(info_df, use_container_width=True)
    with col2:
        st.markdown("### 📊 Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        cat_cols = df.select_dtypes(include='object').columns.tolist()
        st.markdown(f"**🔤 Categorical ({len(cat_cols)}):**")
        st.code(", ".join(cat_cols))
    with col4:
        num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
        st.markdown(f"**🔢 Numerical ({len(num_cols)}):**")
        st.code(", ".join(num_cols))

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EDA & Visualizations
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 📈 EDA & Visualizations")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🎯 Income Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df['income'].value_counts()
        bars = ax.bar(counts.index, counts.values, color=["#667eea","#f5576c"],
                      edgecolor='white', linewidth=1.5, width=0.5)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                    f'{val:,}', ha='center', fontsize=11, fontweight='bold')
        ax.set_title("Income Distribution", fontsize=14, fontweight='bold')
        ax.set_ylabel("Count"); sns.despine()
        st.pyplot(fig); plt.close()
        vc = df['income'].value_counts(normalize=True) * 100
        st.markdown(f"<div class='info-box'>📌 ≤50K: <b>{vc.iloc[0]:.1f}%</b> &nbsp;|&nbsp; >50K: <b>{vc.iloc[1]:.1f}%</b></div>", unsafe_allow_html=True)

    with col2:
        st.markdown("#### 👤 Age vs Income")
        fig, ax = plt.subplots(figsize=(6, 4))
        for grp, color in zip(df['income'].unique(), ["#667eea","#f5576c"]):
            ax.hist(df[df['income']==grp]['age'], bins=30, alpha=0.75,
                    label=grp, color=color, edgecolor='white', linewidth=0.5)
        ax.set_title("Age Distribution by Income", fontsize=14, fontweight='bold')
        ax.set_xlabel("Age"); ax.set_ylabel("Count")
        ax.legend(); sns.despine()
        st.pyplot(fig); plt.close()

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("#### 🎓 Education vs Income")
        fig, ax = plt.subplots(figsize=(8, 5))
        edu = df.groupby(['education','income']).size().unstack(fill_value=0)
        edu.plot(kind='bar', ax=ax, color=["#667eea","#f5576c"], edgecolor='white')
        ax.set_title("Education vs Income", fontsize=14, fontweight='bold')
        ax.set_xlabel(""); ax.tick_params(axis='x', rotation=45)
        ax.legend(title="Income"); sns.despine(); plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col4:
        st.markdown("#### 💼 Occupation vs Income")
        fig, ax = plt.subplots(figsize=(8, 5))
        occ = df.groupby(['occupation','income']).size().unstack(fill_value=0)
        occ.plot(kind='bar', ax=ax, color=["#667eea","#f5576c"], edgecolor='white')
        ax.set_title("Occupation vs Income", fontsize=14, fontweight='bold')
        ax.set_xlabel(""); ax.tick_params(axis='x', rotation=90)
        ax.legend(title="Income"); sns.despine(); plt.tight_layout()
        st.pyplot(fig); plt.close()

    col5, col6 = st.columns(2)
    with col5:
        st.markdown("#### ⏰ Hours-per-week vs Income")
        fig, ax = plt.subplots(figsize=(6, 4))
        for grp, color in zip(df['income'].unique(), ["#667eea","#f5576c"]):
            ax.hist(df[df['income']==grp]['hours-per-week'], bins=25, alpha=0.75,
                    label=grp, color=color, edgecolor='white', linewidth=0.5)
        ax.set_title("Hours-per-week by Income", fontsize=14, fontweight='bold')
        ax.set_xlabel("Hours per Week"); ax.legend(); sns.despine()
        st.pyplot(fig); plt.close()

    with col6:
        st.markdown("#### 🔥 Correlation Heatmap")
        num_df = df.select_dtypes(include=['int64','float64'])
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(num_df.corr(), annot=True, fmt='.2f', cmap='RdYlGn',
                    linewidths=0.5, ax=ax, annot_kws={'size': 9})
        ax.set_title("Correlation Heatmap", fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Model Comparison
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 🤖 Model Comparison")

    if not models_available:
        st.warning("⚠️ Run `python train.py` first to generate model `.pkl` files.")
    else:
        @st.cache_data
        def prepare_test_data(_df, _feat_cols):
            df2 = _df.copy()
            for col in ['capital-gain','capital-loss','fnlwgt']:
                if col in df2.columns:
                    df2[col] = np.log1p(df2[col])
            num_c = df2.select_dtypes(include=['int64','float64']).columns
            for col in num_c:
                Q1 = df2[col].quantile(0.25); Q3 = df2[col].quantile(0.75); IQR = Q3 - Q1
                df2[col] = np.where(df2[col] > Q3 + 1.5*IQR, Q3 + 1.5*IQR, df2[col])
                df2[col] = np.where(df2[col] < Q1 - 1.5*IQR, Q1 - 1.5*IQR, df2[col])
            X2 = df2.drop('income', axis=1)
            income_col = df2['income'].str.strip()
            label_map = {lbl: le.transform([next((c for c in le.classes_ if c.strip() == lbl.strip()), le.classes_[0])])[0] for lbl in income_col.unique()}
            y2 = income_col.map(label_map).values
            X2 = pd.get_dummies(X2, drop_first=True)
            X2 = X2.reindex(columns=_feat_cols, fill_value=0)
            X2[X2.select_dtypes(include=['float64','int64']).columns] = scaler.transform(
                X2.select_dtypes(include=['float64','int64'])
            )
            from sklearn.model_selection import train_test_split
            _, X_t, _, y_t = train_test_split(X2, y2, test_size=0.2, random_state=42)
            return X_t, y_t

        X_test2, y_test2 = prepare_test_data(df, feat_cols)

        results = {name: round(accuracy_score(y_test2, m.predict(X_test2)) * 100, 2)
                   for name, m in models_loaded.items()}

        # Accuracy cards
        card_cls = ["card", "card card-green", "card card-orange", "card card-pink", "card card-blue"]
        cols = st.columns(5)
        for i, (name, acc) in enumerate(results.items()):
            cols[i].markdown(f"<div class='{card_cls[i]}'><h2>{acc}%</h2><p>{name}</p></div>",
                             unsafe_allow_html=True)

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 📊 Accuracy Bar Chart")
            res_df = pd.DataFrame(results.items(), columns=["Model","Accuracy"]).sort_values("Accuracy", ascending=True)
            fig, ax = plt.subplots(figsize=(7, 5))
            colors2 = ["#667eea","#f5576c","#11998e","#f7971e","#4facfe"]
            bars = ax.barh(res_df["Model"], res_df["Accuracy"], color=colors2, edgecolor='white')
            for bar, val in zip(bars, res_df["Accuracy"]):
                ax.text(val - 1.5, bar.get_y() + bar.get_height()/2,
                        f'{val}%', va='center', fontsize=11, color='white', fontweight='bold')
            ax.set_xlim(70, 100)
            ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight='bold')
            ax.set_xlabel("Accuracy (%)"); sns.despine()
            st.pyplot(fig); plt.close()

        with col2:
            st.markdown("#### 📋 Classification Report")
            sel = st.selectbox("Select Model", list(models_loaded.keys()))
            report_df = pd.DataFrame(
                classification_report(y_test2, models_loaded[sel].predict(X_test2), output_dict=True)
            ).transpose().round(3)
            st.dataframe(report_df, use_container_width=True)

        st.markdown("#### 🔲 Confusion Matrices")
        cm_cols = st.columns(5)
        for i, (name, model) in enumerate(models_loaded.items()):
            cm = confusion_matrix(y_test2, model.predict(X_test2))
            fig, ax = plt.subplots(figsize=(3.5, 3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn',
                        xticklabels=['≤50K','>50K'], yticklabels=['≤50K','>50K'],
                        linewidths=0.5, ax=ax)
            ax.set_title(name, fontsize=10, fontweight='bold')
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            plt.tight_layout()
            cm_cols[i].pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Predict Income
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 🔮 Predict Income")
    st.markdown("<div class='info-box'>Fill in the details below and click <b>Predict</b> to see whether the person earns <b>>50K</b> or <b>≤50K</b> per year.</div>", unsafe_allow_html=True)

    if not models_available:
        st.warning("⚠️ Run `python train.py` first to generate model `.pkl` files.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 🔢 Numerical Features")
            age            = st.slider("🎂 Age", 17, 90, 35)
            education_num  = st.slider("🎓 Education Num", 1, 16, 10)
            hours_per_week = st.slider("⏰ Hours per Week", 1, 99, 40)
            capital_gain   = st.number_input("💹 Capital Gain", 0, 99999, 0)
            capital_loss   = st.number_input("📉 Capital Loss", 0, 4356, 0)
            fnlwgt         = st.number_input("📊 Fnlwgt", 10000, 1500000, 189778)

        with col2:
            st.markdown("##### 🔤 Categorical Features (1)")
            workclass      = st.selectbox("🏢 Workclass", sorted(df['workclass'].unique()))
            education      = st.selectbox("🎓 Education", sorted(df['education'].unique()))
            marital_status = st.selectbox("💍 Marital Status", sorted(df['marital-status'].unique()))
            occupation     = st.selectbox("💼 Occupation", sorted(df['occupation'].unique()))

        with col3:
            st.markdown("##### 🔤 Categorical Features (2)")
            relationship   = st.selectbox("👨‍👩‍👧 Relationship", sorted(df['relationship'].unique()))
            race           = st.selectbox("🌍 Race", sorted(df['race'].unique()))
            sex            = st.selectbox("⚧ Sex", sorted(df['sex'].unique()))
            native_country = st.selectbox("🌐 Native Country", sorted(df['native-country'].unique()))

        st.markdown("---")
        selected_model_name = st.selectbox("🤖 Choose Prediction Model", list(models_loaded.keys()))

        if st.button("🔮 Predict Income"):
            input_df = pd.DataFrame([{
                'age': age, 'workclass': workclass, 'fnlwgt': fnlwgt,
                'education': education, 'education-num': education_num,
                'marital-status': marital_status, 'occupation': occupation,
                'relationship': relationship, 'race': race, 'sex': sex,
                'capital-gain': capital_gain, 'capital-loss': capital_loss,
                'hours-per-week': hours_per_week, 'native-country': native_country
            }])

            # Preprocess — same as train.py
            for col in ['capital-gain','capital-loss','fnlwgt']:
                input_df[col] = np.log1p(input_df[col])

            input_df = pd.get_dummies(input_df, drop_first=True)
            input_df = input_df.reindex(columns=feat_cols, fill_value=0)
            input_df[input_df.select_dtypes(include=['float64','int64']).columns] = scaler.transform(
                input_df.select_dtypes(include=['float64','int64'])
            )

            prediction = models_loaded[selected_model_name].predict(input_df)[0]
            result_label = le.inverse_transform([prediction])[0]

            st.markdown("### 🎯 Prediction Result")
            if ">50K" in result_label:
                st.markdown(f"<div class='result-high'>✅ Predicted Income: <b>{result_label}</b> 🎉</div>", unsafe_allow_html=True)
                st.balloons()
            else:
                st.markdown(f"<div class='result-low'>📌 Predicted Income: <b>{result_label}</b></div>", unsafe_allow_html=True)

            st.markdown(f"<div class='info-box'>🤖 Model used: <b>{selected_model_name}</b></div>", unsafe_allow_html=True)
