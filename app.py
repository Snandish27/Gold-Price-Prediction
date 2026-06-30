import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from PIL import Image

st.set_page_config(page_title="Gold Price Prediction", page_icon="🏆", layout="wide")

st.markdown("""
<style>
.main {background-color:#f8f9fa;}
.block-container {padding-top:1rem;}
.metric-box{
padding:15px;border-radius:12px;background:#f1f8ff;border:1px solid #d6e9ff;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("gld_price_data.csv")

@st.cache_resource
def train_model(df):
    X=df.drop(["Date","GLD"],axis=1)
    y=df["GLD"]
    X_train,X_test,y_train,y_test=train_test_split(
        X,y,test_size=0.2,random_state=42
    )
    model=RandomForestRegressor(n_estimators=200,random_state=42)
    model.fit(X_train,y_train)
    pred=model.predict(X_test)

    r2=r2_score(y_test,pred)
    mae=mean_absolute_error(y_test,pred)
    rmse=np.sqrt(mean_squared_error(y_test,pred))

    return model,X_test,y_test,pred,r2,mae,rmse,X

df=load_data()
model,X_test,y_test,pred,r2,mae,rmse,X=train_model(df)

st.title("🏆 Gold Price Prediction using Machine Learning")
st.write(
    "Predict **GLD (Gold ETF Price)** using financial indicators with a "
    "**Random Forest Regressor**."
)

try:
    img=Image.open("image.jpeg")
    st.image(img,use_container_width=True)
except:
    st.info("Add image.jpeg to display a project banner.")

st.sidebar.header("🔮 Enter Feature Values")

spx=st.sidebar.number_input(
    "SPX",float(df["SPX"].min()),float(df["SPX"].max()),
    float(df["SPX"].mean())
)
uso=st.sidebar.number_input(
    "USO",float(df["USO"].min()),float(df["USO"].max()),
    float(df["USO"].mean())
)
slv=st.sidebar.number_input(
    "SLV",float(df["SLV"].min()),float(df["SLV"].max()),
    float(df["SLV"].mean())
)
eur=st.sidebar.number_input(
    "EUR/USD",float(df["EUR/USD"].min()),float(df["EUR/USD"].max()),
    float(df["EUR/USD"].mean())
)

if st.sidebar.button("Predict Gold Price"):
    sample=pd.DataFrame([[spx,uso,slv,eur]],
                        columns=["SPX","USO","SLV","EUR/USD"])
    result=model.predict(sample)[0]
    st.success(f"💰 Predicted Gold Price (GLD): **${result:.2f}**")

st.divider()

c1,c2,c3=st.columns(3)
c1.metric("R² Score",f"{r2:.4f}")
c2.metric("MAE",f"{mae:.4f}")
c3.metric("RMSE",f"{rmse:.4f}")

st.divider()

col1,col2=st.columns([1,1])

with col1:
    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())
    st.write("Dataset Shape:",df.shape)

with col2:
    st.subheader("📊 Correlation Heatmap")
    fig,ax=plt.subplots(figsize=(6,5))
    corr=df.drop(columns=["Date"]).corr(numeric_only=True)
    im=ax.imshow(corr,cmap="YlGnBu")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns,rotation=45,ha="right")
    ax.set_yticklabels(corr.columns)
    plt.colorbar(im)
    st.pyplot(fig)

st.divider()

col3,col4=st.columns(2)

with col3:
    st.subheader("📈 Actual vs Predicted")
    fig,ax=plt.subplots(figsize=(6,5))
    ax.scatter(y_test,pred,alpha=0.7)
    mn=min(y_test.min(),pred.min())
    mx=max(y_test.max(),pred.max())
    ax.plot([mn,mx],[mn,mx],"r--")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    st.pyplot(fig)

with col4:
    st.subheader("⭐ Feature Importance")
    imp=pd.Series(model.feature_importances_,index=X.columns).sort_values()
    fig,ax=plt.subplots(figsize=(6,5))
    ax.barh(imp.index,imp.values)
    ax.set_xlabel("Importance")
    st.pyplot(fig)

st.divider()

with st.expander("📊 Dataset Statistics"):
    st.dataframe(df.describe())

csv=df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇ Download Dataset",
    data=csv,
    file_name="gold_price_dataset.csv",
    mime="text/csv"
)

st.markdown("---")
st.caption("Built with ❤️ using Streamlit, Scikit-learn and Random Forest Regressor.")
