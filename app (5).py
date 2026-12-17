# AEGIS - Simple Health Insurance Medical Cost Estimator
# Run locally: streamlit run app.py

import io
import urllib.request

import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# -------------------- PAGE SETUP --------------------
st.set_page_config(
    page_title="AEGIS - Medical Cost Estimator",
    page_icon="🛡️",
    layout="wide"
)

# -------------------- SIMPLE DESIGN --------------------
st.markdown("""
<style>
.stApp { background-color: #f4f7fb; color: #183047; }
[data-testid="stSidebar"] { background-color: #12324a; }
[data-testid="stSidebar"] * { color: white !important; }
.main-title {
    background: linear-gradient(100deg, #123b5d, #167d91);
    padding: 25px; border-radius: 14px; color: white;
}
.main-title h1 { color: white; margin: 0; }
.main-title p { color: #e7f4f8; margin-bottom: 0; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-title">
    <h1>🛡️ AEGIS</h1>
    <p>Machine Learning Based Health Insurance Cost Estimation</p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Academic prototype: this application estimates historical medical charges. "
    "It does not provide an actual insurance-company quotation."
)

# -------------------- DATASET --------------------
REQUIRED_COLUMNS = [
    "age", "sex", "bmi", "children", "smoker", "region", "charges"
]
NUMERIC_COLUMNS = ["age", "bmi", "children"]
CATEGORICAL_COLUMNS = ["sex", "smoker", "region"]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
)

@st.cache_data
def download_dataset():
    with urllib.request.urlopen(DATASET_URL, timeout=20) as response:
        file_data = response.read()
    return pd.read_csv(io.BytesIO(file_data))

def prepare_dataset(data):
    data = data.copy()
    data.columns = [str(col).strip().lower() for col in data.columns]

    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Dataset is missing these columns: " + ", ".join(missing_columns)
        )

    data = data[REQUIRED_COLUMNS]

    for col in NUMERIC_COLUMNS + ["charges"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in CATEGORICAL_COLUMNS:
        data[col] = data[col].astype("string").str.strip().str.lower()

    data = data.dropna(subset=["charges"])
    data = data[data["charges"] >= 0]

    if len(data) < 20:
        raise ValueError("Dataset must contain at least 20 valid records.")

    return data

# Sidebar: automatic dataset or optional upload
st.sidebar.title("AEGIS Menu")
st.sidebar.write("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Optional: upload insurance.csv",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        raw_data = pd.read_csv(uploaded_file)
        dataset_source = "Uploaded CSV file"
    else:
        raw_data = download_dataset()
        dataset_source = "Public Medical Cost Personal Dataset"

    df = prepare_dataset(raw_data)

except Exception as error:
    st.error("Dataset could not be loaded.")
    st.write("Reason:", str(error))
    st.write("Please upload a valid insurance.csv file using the sidebar.")
    st.stop()

# -------------------- MODEL TRAINING --------------------
@st.cache_resource
def train_model(data_csv):
    data = pd.read_csv(io.BytesIO(data_csv))
    data = prepare_dataset(data)

    X = data[FEATURE_COLUMNS]
    y = data["charges"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
        ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS)
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results = {
        "r2": r2_score(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "train_count": len(X_train),
        "test_count": len(X_test)
    }

    return model, results

dataset_bytes = df.to_csv(index=False).encode("utf-8")

with st.spinner("Training the AEGIS machine learning model..."):
    model, results = train_model(dataset_bytes)

st.sidebar.success("Dataset and model are ready")
st.sidebar.caption(dataset_source)
st.sidebar.caption(f"{len(df):,} records loaded")

# -------------------- NAVIGATION --------------------
page = st.sidebar.radio(
    "Select Page",
    ["Prediction", "Compare Profiles", "Dataset", "Model Performance", "About"]
)

def get_user_input(prefix=""):
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age", min_value=18, max_value=100, value=30, key=prefix + "age"
        )
        sex = st.selectbox(
            "Sex", ["female", "male"], key=prefix + "sex"
        )

    with col2:
        bmi = st.number_input(
            "BMI", min_value=10.0, max_value=80.0,
            value=25.0, step=0.1, key=prefix + "bmi"
        )
        children = st.number_input(
            "Number of children", min_value=0, max_value=10,
            value=0, key=prefix + "children"
        )

    with col3:
        smoker = st.selectbox(
            "Smoking status", ["no", "yes"], key=prefix + "smoker"
        )
        region = st.selectbox(
            "Region",
            ["northeast", "northwest", "southeast", "southwest"],
            key=prefix + "region"
        )

    return {
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }

def format_money(value):
    return f"${value:,.2f}"

# -------------------- PREDICTION PAGE --------------------
if page == "Prediction":
    st.header("Medical Cost Prediction")
    st.write("Enter personal details to estimate annual medical charges.")

    user_data = get_user_input()

    if st.button("Predict Medical Cost", type="primary"):
        input_data = pd.DataFrame([user_data], columns=FEATURE_COLUMNS)
        prediction = float(model.predict(input_data)[0])

        st.success("Prediction completed!")
        st.metric("Estimated Annual Medical Charges", format_money(prediction))
        st.caption(
            "The dataset uses US-dollar medical charges. This is an estimate, "
            "not an actual insurance premium."
        )

        result_data = pd.DataFrame([{
            **user_data,
            "estimated_charges": prediction
        }])

        st.download_button(
            "Download Prediction",
            result_data.to_csv(index=False),
            file_name="aegis_prediction.csv",
            mime="text/csv"
        )

# -------------------- COMPARE PAGE --------------------
elif page == "Compare Profiles":
    st.header("Compare Two Profiles")

    left, right = st.columns(2)

    with left:
        st.subheader("Profile A")
        profile_a = get_user_input("a_")

    with right:
        st.subheader("Profile B")
        profile_b = get_user_input("b_")

    if st.button("Compare Medical Costs", type="primary"):
        compare_data = pd.DataFrame(
            [profile_a, profile_b], columns=FEATURE_COLUMNS
        )
        predictions = model.predict(compare_data)

        value_a = float(predictions[0])
        value_b = float(predictions[1])

        col1, col2, col3 = st.columns(3)
        col1.metric("Profile A", format_money(value_a))
        col2.metric("Profile B", format_money(value_b))
        col3.metric("Difference (A - B)", format_money(value_a - value_b))

        chart_data = pd.DataFrame({
            "Profile": ["Profile A", "Profile B"],
            "Estimated Charges": [value_a, value_b]
        })
        st.bar_chart(chart_data.set_index("Profile"))

# -------------------- DATASET PAGE --------------------
elif page == "Dataset":
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Columns", len(df.columns))
    col3.metric("Missing Values", int(df.isna().sum().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Medical Charges Distribution")
    st.bar_chart(
        df["charges"].round(-3).value_counts().sort_index()
    )

    st.subheader("Average Charges by Smoking Status")
    smoker_charges = df.groupby("smoker")["charges"].mean()
    st.bar_chart(smoker_charges)

    st.download_button(
        "Download Complete Dataset",
        df.to_csv(index=False),
        file_name="insurance_dataset.csv",
        mime="text/csv"
    )

# -------------------- MODEL PERFORMANCE PAGE --------------------
elif page == "Model Performance":
    st.header("Model Performance")
    st.write("Selected algorithm: Gradient Boosting Regressor")

    col1, col2, col3 = st.columns(3)
    col1.metric("R² Score", f"{results['r2']:.3f}")
    col2.metric("MAE", format_money(results["mae"]))
    col3.metric("RMSE", format_money(results["rmse"]))

    st.write(f"Training records: {results['train_count']}")
    st.write(f"Testing records: {results['test_count']}")

    st.subheader("Evaluation Metrics")
    st.write("**R² Score:** Measures how much variation in charges is explained by the model.")
    st.write("**MAE:** Average absolute difference between actual and predicted charges.")
    st.write("**RMSE:** Square root of average squared prediction errors.")

# -------------------- ABOUT PAGE --------------------
elif page == "About":
    st.header("About AEGIS")

    st.write(
        "AEGIS is a machine learning based academic project that estimates "
        "annual medical expenses using age, sex, BMI, number of children, "
        "smoking status and region."
    )

    st.subheader("Technology Used")
    st.write("- Python")
    st.write("- Streamlit")
    st.write("- Pandas")
    st.write("- Scikit-learn")
    st.write("- Gradient Boosting Regressor")

    st.subheader("Limitations")
    st.write("- Uses a small public US medical charges dataset.")
    st.write("- Does not calculate actual insurance-company premiums.")
    st.write("- Predictions depend on the quality and coverage of the dataset.")

st.divider()
st.caption(
    "AEGIS | Academic Machine Learning Project | "
    "Estimates are illustrative and are not binding insurance quotations."
)
