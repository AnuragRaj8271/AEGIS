import io
import urllib.request
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
st.set_page_config(page_title="AEGIS | Medical Cost Estimator", page_icon="🛡️", layout="wide")

DATA_URLS = [
    "https://raw.githubusercontent.com/krish1407/Medical-Cost-Personal-Datasets/master/insurance.csv",
    "https://raw.githubusercontent.com/sandippalave/Medical-Cost-Personal-Datasets/main/data.csv",
]
COLS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
NUM = ["age", "bmi", "children"]
CAT = ["sex", "smoker", "region"]
FEATURES = NUM + CAT

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:Inter,sans-serif}
.stApp{background:#f4f7fb;color:#172b4d}
[data-testid="stSidebar"]{background:#10243a}
[data-testid="stSidebar"] *{color:#f8fafc!important}
.hero{background:linear-gradient(115deg,#123b5d,#147d91);padding:30px 34px;border-radius:18px;color:white;margin-bottom:18px}
.hero h1{color:white;font-size:2.5rem;margin:0}
.hero p{color:#e2f3fa;font-size:1.05rem;margin:8px 0 0}
.section{color:#17324d;font-size:1.25rem;font-weight:750;border-bottom:2px solid #dbe7f0;padding-bottom:8px;margin:20px 0 12px}
.note{background:#e8f3fb;border-left:4px solid #1683a5;padding:13px 16px;border-radius:8px;color:#17324d}
div[data-testid="stMetric"]{background:white;border:1px solid #e2eaf2;padding:14px;border-radius:12px}
.stButton button,.stDownloadButton button{background:#126b88;color:white;border:0;border-radius:9px;font-weight:650}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def get_dataset():
    errors=[]
    for url in DATA_URLS:
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                raw=r.read()
            df=pd.read_csv(io.BytesIO(raw))
            df.columns=[str(c).strip().lower() for c in df.columns]
            if set(COLS).issubset(df.columns):
                return df[COLS].to_csv(index=False).encode(), url
        except Exception as e:
            errors.append(str(e))
    raise RuntimeError("Dataset download failed. " + " | ".join(errors))

@st.cache_resource(show_spinner="Training AEGIS Gradient Boosting model...")
def train(raw):
    df=pd.read_csv(io.BytesIO(raw))
    df.columns=[str(c).strip().lower() for c in df.columns]
    df=df[COLS].copy()
    for c in NUM+["charges"]:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    for c in CAT:
        df[c]=df[c].astype("string").str.strip().str.lower()
    df=df.dropna(subset=["charges"])
    df=df[df.charges>=0]
    prep=ColumnTransformer([
        ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),
        ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),CAT)
    ])
    pipe=Pipeline([("preprocess",prep),("model",GradientBoostingRegressor(
        n_estimators=150,learning_rate=0.05,max_depth=3,random_state=42,loss="huber"))])
    X=df[FEATURES]; y=df["charges"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
    m={"r2":r2_score(yte,pred),"mae":mean_absolute_error(yte,pred),
       "rmse":np.sqrt(mean_squared_error(yte,pred)),"n":len(df),"test_n":len(yte)}
    return pipe,m,df

def usd(v): return f"${v:,.2f}"

def profile(prefix=""):
    c1,c2,c3=st.columns(3)
    with c1:
        age=st.number_input(prefix+"Age",18,100,30,key=prefix+"age")
        sex=st.selectbox(prefix+"Sex",["female","male"],key=prefix+"sex")
    with c2:
        bmi=st.number_input(prefix+"BMI",10.0,80.0,25.0,.1,key=prefix+"bmi")
        children=st.number_input(prefix+"Children",0,10,0,key=prefix+"children")
    with c3:
        smoker=st.selectbox(prefix+"Smoker",["no","yes"],key=prefix+"smoker")
        region=st.selectbox(prefix+"Region",["northeast","northwest","southeast","southwest"],key=prefix+"region")
    return {"age":age,"sex":sex,"bmi":bmi,"children":children,"smoker":smoker,"region":region}

st.markdown('<div class="hero"><h1>🛡️ AEGIS</h1><p>Machine Learning Based Health Insurance Cost Estimation</p></div>',unsafe_allow_html=True)
st.markdown('<div class="note"><b>Academic prototype:</b> Estimates historical annual medical charges. It is not an actual insurer quote, policy premium, or medical advice.</div>',unsafe_allow_html=True)

with st.sidebar:
    st.title("🛡️ AEGIS")
    st.caption("Medical cost estimation system")
    st.markdown("---")
    st.write("The public 1,338-record dataset loads automatically.")
    uploaded=st.file_uploader("Optional: upload your own insurance.csv",type=["csv"])
    page=st.radio("Navigation",["Prediction","Compare Profiles","Dataset & Analytics","Model Performance","About"])

try:
    if uploaded:
        raw=uploaded.getvalue(); source=f"Uploaded: {uploaded.name}"
    else:
        raw,source=get_dataset()
    model,metrics,df=train(raw)
except Exception as e:
    st.error(f"Could not load data/train model: {e}")
    st.info("Check your internet connection or upload insurance.csv. Required columns: "+", ".join(COLS))
    st.stop()

with st.sidebar:
    st.success(f"Dataset ready: {metrics['n']:,} records")
    st.caption(source)

if page=="Prediction":
    st.markdown('<div class="section">Individual Cost Prediction</div>',unsafe_allow_html=True)
    st.write("Enter a person's demographic and lifestyle details.")
    p=profile()
    if st.button("Estimate Medical Cost",use_container_width=True):
        value=float(model.predict(pd.DataFrame([p],columns=FEATURES))[0])
        st.metric("Estimated annual medical charges",usd(value))
        st.caption("Estimate is in the dataset's US-dollar units; it is not an insurance-company quotation.")
        st.download_button("Download result CSV",pd.DataFrame([{**p,"estimated_charges":value}]).to_csv(index=False),
                           "aegis_prediction.csv","text/csv")

elif page=="Compare Profiles":
    st.markdown('<div class="section">Compare Two Profiles</div>',unsafe_allow_html=True)
    a_col,b_col=st.columns(2)
    with a_col:
        st.subheader("Profile A"); a=profile("A ")
    with b_col:
        st.subheader("Profile B"); b=profile("B ")
    if st.button("Compare Costs",use_container_width=True):
        vals=model.predict(pd.DataFrame([a,b],columns=FEATURES))
        x,y=map(float,vals)
        c1,c2,c3=st.columns(3)
        c1.metric("Profile A",usd(x)); c2.metric("Profile B",usd(y)); c3.metric("A − B",usd(x-y))
        st.plotly_chart(px.bar(pd.DataFrame({"Profile":["A","B"],"Estimated charges":[x,y]}),
                               x="Profile",y="Estimated charges",title="Estimated annual charges"),use_container_width=True)

elif page=="Dataset & Analytics":
    st.markdown('<div class="section">Dataset Overview</div>',unsafe_allow_html=True)
    a,b,c=st.columns(3); a.metric("Records",f"{len(df):,}"); b.metric("Columns",len(df.columns)); c.metric("Missing values",int(df.isna().sum().sum()))
    st.dataframe(df.head(20),use_container_width=True)
    st.download_button("Download complete dataset CSV",df.to_csv(index=False),"aegis_insurance_dataset.csv","text/csv")
    st.plotly_chart(px.histogram(df,x="charges",nbins=35,title="Medical charges distribution"),use_container_width=True)
    st.plotly_chart(px.bar(df.groupby("smoker",as_index=False).charges.mean(),x="smoker",y="charges",
                           color="smoker",title="Average charges by smoking status"),use_container_width=True)
    st.plotly_chart(px.scatter(df,x="age",y="charges",color="smoker",title="Age vs charges"),use_container_width=True)

elif page=="Model Performance":
    st.markdown('<div class="section">Gradient Boosting Model Performance</div>',unsafe_allow_html=True)
    a,b,c=st.columns(3); a.metric("R²",f"{metrics['r2']:.3f}"); b.metric("MAE",usd(metrics["mae"])); c.metric("RMSE",usd(metrics["rmse"]))
    st.write(f"Training records: **{metrics['n']-metrics['test_n']:,}**")
    st.write(f"Testing records: **{metrics['test_n']:,}**")
    st.info("Metrics are calculated on a held-out 20% test split (random_state=42); results may differ from the report if settings differ.")
    st.write("R² measures explained variation. MAE is average absolute error. RMSE penalizes larger errors more strongly.")

elif page=="About":
    st.markdown('<div class="section">About AEGIS</div>',unsafe_allow_html=True)
    st.write("AEGIS estimates annual medical charges from age, sex, BMI, children, smoking status and region.")
    st.write("Model: Gradient Boosting Regressor. Preprocessing: median imputation, standard scaling and one-hot encoding.")
    st.write("Stack: Python, Streamlit, Pandas, NumPy, Scikit-learn and Plotly.")
    st.warning("The public dataset represents historical charges from a US dataset. It is not an Indian health-insurance pricing dataset and must not be used for real underwriting decisions.")

st.markdown("---")
st.caption("AEGIS | Academic project | Estimates are illustrative, not binding insurance quotes.")
