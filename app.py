import streamlit as st
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="AEGIS Medical Cost Estimator", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.stApp {background:#f4f7fb;color:#183047}
[data-testid="stSidebar"] {background:#12324a}
[data-testid="stSidebar"] * {color:white}
h1,h2,h3,p,label {color:#183047}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ AEGIS")
st.subheader("Machine Learning Based Health Insurance Cost Estimation")
st.info("Academic project: predicts historical medical charges. It does not provide an actual insurance-company quote.")

REQUIRED = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
DATA_URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"

@st.cache_data
def get_public_data():
    data = pd.read_csv(DATA_URL)
    data.columns = [str(c).strip().lower() for c in data.columns]
    return data

def clean_data(data):
    data = data.copy()
    data.columns = [str(c).strip().lower() for c in data.columns]
    missing = [c for c in REQUIRED if c not in data.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    data = data[REQUIRED]
    for col in ["age", "bmi", "children", "charges"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ["sex", "smoker", "region"]:
        data[col] = data[col].astype("string").str.strip().str.lower()
    data = data.dropna(subset=["age", "bmi", "children", "charges"])
    data = data[data["charges"] >= 0]
    if len(data) < 20:
        raise ValueError("Please provide at least 20 valid rows.")
    return data

st.sidebar.header("AEGIS Menu")
uploaded = st.sidebar.file_uploader("Optional: upload insurance.csv", type=["csv"])

try:
    if uploaded is not None:
        source_data = pd.read_csv(uploaded)
        source_name = uploaded.name
    else:
        source_data = get_public_data()
        source_name = "Public Medical Cost Personal Dataset"
    df = clean_data(source_data)
except Exception as error:
    st.error("Dataset could not be loaded.")
    st.write(str(error))
    st.warning("Check your internet connection or upload insurance.csv. Required columns: age, sex, bmi, children, smoker, region, charges.")
    st.stop()

# Train the regression model.
X = df[FEATURES].copy()
y = df["charges"].copy()
X = pd.get_dummies(X, columns=["sex", "smoker", "region"], dtype=int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = GradientBoostingRegressor(
    n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
)
model.fit(X_train, y_train)

test_predictions = model.predict(X_test)
r2 = r2_score(y_test, test_predictions)
mae = mean_absolute_error(y_test, test_predictions)

# Keep training columns so new user inputs have the same encoded format.
MODEL_COLUMNS = X.columns.tolist()

def predict_cost(profile):
    row = pd.DataFrame([profile])
    row = pd.get_dummies(row, columns=["sex", "smoker", "region"], dtype=int)
    row = row.reindex(columns=MODEL_COLUMNS, fill_value=0)
    return float(model.predict(row)[0])

st.sidebar.success(f"Dataset loaded: {len(df):,} records")
st.sidebar.caption(source_name)
page = st.sidebar.radio("Choose section", ["Predict Cost", "Compare Profiles", "Dataset", "Model Results", "About"])

def input_profile(prefix=""):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", 18, 100, 30, key=prefix+"age")
        sex = st.selectbox("Sex", ["female", "male"], key=prefix+"sex")
    with c2:
        bmi = st.number_input("BMI", 10.0, 80.0, 25.0, 0.1, key=prefix+"bmi")
        children = st.number_input("Number of children", 0, 10, 0, key=prefix+"children")
    with c3:
        smoker = st.selectbox("Smoker", ["no", "yes"], key=prefix+"smoker")
        region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"], key=prefix+"region")
    return {"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}

def money(value):
    return f"${value:,.2f}"

if page == "Predict Cost":
    st.header("Individual Medical Cost Prediction")
    st.write("Enter the person's details:")
    profile = input_profile()
    if st.button("Predict Medical Cost", type="primary"):
        estimate = predict_cost(profile)
        st.success("Prediction completed")
        st.metric("Estimated annual medical charges", money(estimate))
        st.caption("Estimate is in the dataset's US-dollar units. It is not an actual insurance premium.")

elif page == "Compare Profiles":
    st.header("Compare Two Profiles")
    left, right = st.columns(2)
    with left:
        st.subheader("Profile A")
        profile_a = input_profile("a_")
    with right:
        st.subheader("Profile B")
        profile_b = input_profile("b_")
    if st.button("Compare Costs", type="primary"):
        cost_a = predict_cost(profile_a)
        cost_b = predict_cost(profile_b)
        c1, c2, c3 = st.columns(3)
        c1.metric("Profile A", money(cost_a))
        c2.metric("Profile B", money(cost_b))
        c3.metric("Difference A - B", money(cost_a - cost_b))

elif page == "Dataset":
    st.header("Dataset Overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing values", int(df.isna().sum().sum()))
    st.dataframe(df.head(25), use_container_width=True)
    st.subheader("Average Charges by Smoking Status")
    st.bar_chart(df.groupby("smoker")["charges"].mean())
    st.subheader("Average Charges by Region")
    st.bar_chart(df.groupby("region")["charges"].mean())
    st.download_button("Download dataset CSV", df.to_csv(index=False), "insurance_dataset.csv", "text/csv")

elif page == "Model Results":
    st.header("Gradient Boosting Model Results")
    c1, c2 = st.columns(2)
    c1.metric("R² Score", f"{r2:.3f}")
    c2.metric("Mean Absolute Error", money(mae))
    st.write(f"Training records: {len(X_train):,}")
    st.write(f"Testing records: {len(X_test):,}")
    st.write("R² measures the variation explained by the model. MAE is the average absolute prediction error.")

elif page == "About":
    st.header("About AEGIS")
    st.write("AEGIS estimates annual medical charges using age, sex, BMI, number of children, smoking status and region.")
    st.write("Algorithm: Gradient Boosting Regressor (supervised regression).")
    st.write("Libraries: Python, Streamlit, Pandas and Scikit-learn.")
    st.warning("The public dataset contains historical US medical charges. This academic prototype is not a real insurance pricing system.")

st.divider()
st.caption("AEGIS | Academic Machine Learning Project | Estimates are illustrative only.")
