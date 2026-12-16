import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="AEGIS | Insurance Cost Estimator", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.stApp {background: #f5f7fb;}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 1.5rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#176b87); color:white; margin-bottom:1rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#d9edf5; margin:.35rem 0 0 0;}
.metric-card {background:white; border:1px solid #e5eaf0; padding:1rem; border-radius:14px;}
.small-note {color:#64748b; font-size:.88rem;}
</style>
<div class="hero">
<h1>🛡️ AEGIS</h1>
<p>Machine Learning Based Health Insurance Cost Estimation</p>
</div>
""", unsafe_allow_html=True)

st.caption("Academic demonstration prototype. Predictions are estimates of medical expenses, not insurance quotations.")

EXPECTED = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]

@st.cache_data
def read_csv(file):
    return pd.read_csv(file)

def clean_dataset(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in EXPECTED if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    for c in NUMERIC + ["charges"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=EXPECTED)
    df = df[(df["age"] > 0) & (df["bmi"] > 0) & (df["children"] >= 0) & (df["charges"] > 0)]
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip().str.lower()
    return df

@st.cache_resource
def train_model(data_hash, df):
    X = df[NUMERIC + CATEGORICAL]
    y = df["charges"]
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])
    model = Pipeline([
        ("preprocess", preprocessor),
        ("regressor", GradientBoostingRegressor(random_state=42, n_estimators=150, learning_rate=0.05, max_depth=2))
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "actual": y_test.reset_index(drop=True),
        "predicted": pd.Series(pred)
    }
    return model, metrics

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload insurance.csv", type=["csv"])
    st.markdown("**Required columns**")
    st.code("age, sex, bmi, children, smoker, region, charges", language="text")
    st.markdown("---")
    st.markdown("**Dataset source**")
    st.markdown("[Kaggle: Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)")
    st.caption("Upload the CSV to train the model in this app session.")

if uploaded is None:
    st.info("Upload the insurance dataset from the sidebar to train AEGIS and unlock predictions and analytics.")
    st.subheader("How AEGIS works")
    c1, c2, c3 = st.columns(3)
    c1.markdown("### 1 · Input\nEnter a person's age, BMI, family and lifestyle details.")
    c2.markdown("### 2 · ML model\nA Gradient Boosting regression pipeline learns from historical records.")
    c3.markdown("### 3 · Estimate\nView the estimated annual medical expense and compare profiles.")
    st.warning("This prototype does not include the original report's dataset or trained pickle model. Upload the dataset to train it.")
    st.stop()

try:
    raw = read_csv(uploaded)
    df = clean_dataset(raw)
except Exception as e:
    st.error(f"Dataset could not be loaded: {e}")
    st.stop()

if len(df) < 30:
    st.error("Please upload a dataset with at least 30 valid rows.")
    st.stop()

model, metrics = train_model(str(uploaded.name) + str(len(df)) + str(df['charges'].sum()), df)

tab_predict, tab_compare, tab_analytics, tab_about = st.tabs(
    ["💡 Premium Estimator", "⚖️ Compare Profiles", "📊 Analytics", "ℹ️ About"]
)

def profile_form(prefix, default_age=30, default_bmi=25.0, default_children=0):
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider(f"{prefix}Age", 18, 64, default_age, key=f"{prefix}_age")
        bmi = st.number_input(f"{prefix}BMI", min_value=15.0, max_value=55.0, value=default_bmi, step=0.1, key=f"{prefix}_bmi")
        children = st.selectbox(f"{prefix}Children", list(range(6)), index=default_children, key=f"{prefix}_children")
    with col2:
        sex = st.selectbox(f"{prefix}Sex", sorted(df["sex"].unique()), key=f"{prefix}_sex")
        smoker = st.selectbox(f"{prefix}Smoker", sorted(df["smoker"].unique()), key=f"{prefix}_smoker")
        region = st.selectbox(f"{prefix}Region", sorted(df["region"].unique()), key=f"{prefix}_region")
    return {"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}

def predict(profile):
    return float(model.predict(pd.DataFrame([profile]))[0])

with tab_predict:
    st.subheader("Estimate annual medical expenses")
    st.write("Enter the profile details below.")
    profile = profile_form("main_")
    if st.button("Calculate Estimate", type="primary", use_container_width=True):
        amount = predict(profile)
        st.success("Prediction generated successfully")
        a, b = st.columns([2, 1])
        with a:
            st.metric("Estimated annual medical expense", f"${amount:,.2f}")
            st.caption("Illustrative estimate based on the uploaded historical dataset.")
        with b:
            st.metric("Model R²", f"{metrics['r2']:.3f}")
        st.info("This value represents predicted medical expenses in the dataset. It is not an insurer-issued premium or a binding quotation.")

with tab_compare:
    st.subheader("Compare two customer profiles")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Profile A")
        p1 = profile_form("a_", 25, 23.5, 0)
    with right:
        st.markdown("#### Profile B")
        p2 = profile_form("b_", 45, 30.0, 1)
    if st.button("Compare Profiles", type="primary"):
        v1, v2 = predict(p1), predict(p2)
        c1, c2, c3 = st.columns(3)
        c1.metric("Profile A estimate", f"${v1:,.2f}")
        c2.metric("Profile B estimate", f"${v2:,.2f}")
        c3.metric("Difference (B − A)", f"${v2-v1:,.2f}")

with tab_analytics:
    st.subheader("Dataset and model analytics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Valid records", f"{len(df):,}")
    m2.metric("R² score", f"{metrics['r2']:.3f}")
    m3.metric("MAE", f"${metrics['mae']:,.0f}")
    m4.metric("RMSE", f"${metrics['rmse']:,.0f}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Medical expense distribution**")
        fig, ax = plt.subplots()
        ax.hist(df["charges"], bins=25)
        ax.set_xlabel("Annual medical expenses ($)")
        ax.set_ylabel("Number of records")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.markdown("**Average expense by smoking status**")
        avg = df.groupby("smoker", as_index=False)["charges"].mean()
        fig, ax = plt.subplots()
        ax.bar(avg["smoker"], avg["charges"])
        ax.set_ylabel("Average expenses ($)")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Actual vs predicted values (test split)**")
    chart_df = pd.DataFrame({"Actual": metrics["actual"], "Predicted": metrics["predicted"]})
    st.scatter_chart(chart_df, x="Actual", y="Predicted")
    st.markdown("**Dataset preview**")
    st.dataframe(df.head(10), use_container_width=True)

with tab_about:
    st.subheader("Project overview")
    st.write("""
    AEGIS is a machine-learning demonstration that estimates annual medical expenses using
    age, sex, body mass index (BMI), number of children, smoking status and region.
    It uses a scikit-learn preprocessing pipeline with numerical scaling, categorical one-hot
    encoding and a Gradient Boosting regressor.
    """)
    st.markdown("**Model evaluation**")
    st.write(f"R²: {metrics['r2']:.4f} · MAE: ${metrics['mae']:,.2f} · RMSE: ${metrics['rmse']:,.2f}")
    st.markdown("**Limitations**")
    st.write("""
    - The public dataset is small and may not represent current or local insurance pricing.
    - The target is historical medical expenses, not a real insurer's premium.
    - Predictions should not be used for medical, underwriting or financial decisions.
    - Dataset quality and model performance depend on the CSV uploaded by the user.
    """)
