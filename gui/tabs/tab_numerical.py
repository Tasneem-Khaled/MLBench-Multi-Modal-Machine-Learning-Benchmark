from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import streamlit as st


ROOT=Path(__file__).resolve().parents[2]/"part_a_numerical"
DATA=ROOT/"data"/"processed"
LINEAR=ROOT/"linear_regression"


@st.cache_resource
def load_models():
    preprocessor=joblib.load(DATA/"fitted_preprocessor.pkl")
    linear=joblib.load(LINEAR/"linear_model_v2.pkl")
    scratch=dict(np.load(LINEAR/"scratch_models_v2.npz"))
    knn=joblib.load(DATA/"best_knn_model.pkl")
    return preprocessor,linear,scratch,knn


@st.cache_data
def load_data():
    return pd.read_csv(DATA/"X_train_raw.csv")


def predict_car(car):
    preprocessor,linear,scratch,knn=load_models()
    X=preprocessor.transform(car)
    if hasattr(X,"toarray"):
        X=X.toarray()
    X=pd.DataFrame(X,columns=preprocessor.get_feature_names_out())
    linear_pred=np.expm1(linear.predict(X[linear.feature_names_in_]))[0]
    scratch_pred=np.expm1(X[scratch["features"]].to_numpy() @ scratch["weights"] + scratch["bias"])[0]
    knn_pred=knn.predict(car)[0]
    ensemble_pred=(linear_pred + knn_pred)/2
    return {"Linear Regression":linear_pred,"From Scratch":scratch_pred,"KNN":knn_pred,"Ensemble":ensemble_pred}


@st.cache_data
def load_demo_data():
    X=pd.read_csv(DATA/"X_test_raw.csv")
    y=pd.read_csv(DATA/"y_test.csv")["selling_price"]
    return X,y


def show_predictions(car,actual=None):
    try:
        predictions=predict_car(car)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return
    st.subheader("Predicted Prices")
    if actual is not None:
        st.metric("Actual dataset price",f"₹{actual:,.0f}")
    for col,(name,price) in zip(st.columns(4),predictions.items()):
        col.metric(name,f"₹{price:,.0f}")
    results=pd.DataFrame({"Model":list(predictions),"Price":list(predictions.values())})
    colors={"Linear Regression":"#4C78A8","From Scratch":"#9B72CF","KNN":"#E0A15B","Ensemble":"#2A9D8F"}
    fig=px.bar(results,x="Model",y="Price",color="Model",color_discrete_map=colors,text_auto=".3s",title="Model Predictions")
    fig.update_layout(template="plotly_white",height=400,showlegend=False,yaxis_title="Price (INR)")
    st.plotly_chart(fig,use_container_width=True)
    if actual is not None:
        errors=results.copy()
        errors["Absolute error (INR)"]=(errors["Price"]-actual).abs()
        if actual != 0:
            errors["Absolute percentage error (%)"]=errors["Absolute error (INR)"]/abs(actual)*100
        st.dataframe(errors.round(2),hide_index=True,use_container_width=True)
    st.caption("The ensemble averages Linear Regression and KNN. Estimates are based on the dataset's historical price range (up to model year 2020).")


def render():
    st.header("Car Price Prediction")
    st.caption("Enter the car specifications to estimate its selling price in INR.")
    df=load_data()

    demos={"Maruti Omni — 2012":4,"Maruti Alto K10 — 2018":9,"Maruti Swift Dzire — 2015":3,"Hyundai i20 — 2018":5}
    mode=st.radio("Choose input method",["Demo Examples","Manual Input"],horizontal=True,key="num_mode")

    if mode=="Demo Examples":
        choice=st.selectbox("Choose a car",list(demos))
        X_demo,y_demo=load_demo_data()
        i=demos[choice]
        car=X_demo.iloc[[i]]
        st.caption("Selected example from the held-out dataset. Specifications are loaded exactly as recorded. Individual demo errors are not overall test metrics.")
        details=car.drop(columns=["age_squared","km_per_year","power_to_engine"]).iloc[0]
        st.table(details.astype(str).rename("Value").to_frame())
        if st.button("Predict Price"):
            show_predictions(car,y_demo.iloc[i])
        return

    a,b=st.columns(2)
    brand=a.selectbox("Brand",sorted(df["brand"].dropna().unique()))
    model=b.selectbox("Model",sorted(df.loc[df["brand"]==brand,"model"].dropna().unique()))
    year_min=int(df["year"].min())
    year_max=2020

    with st.form("car_details"):
        a,b,c=st.columns(3)
        year=a.number_input("Manufacture year",min_value=year_min,max_value=year_max,value=2017,step=1)
        km_driven=b.number_input("KM driven",min_value=0,value=50000,step=1000)
        fuel=c.selectbox("Fuel",sorted(df["fuel"].dropna().unique()))
        a,b,c=st.columns(3)
        seller_type=a.selectbox("Seller type",sorted(df["seller_type"].dropna().unique()))
        transmission=b.selectbox("Transmission",sorted(df["transmission"].dropna().unique()))
        owner=c.selectbox("Owner",["First Owner","Second Owner","Third Owner","Fourth & Above Owner","Test Drive Car"])
        a,b,c=st.columns(3)
        mileage_unit="km/kg" if fuel in ["CNG","LPG"] else "kmpl"
        mileage=a.number_input("Mileage (km/L or km/kg, by fuel)",min_value=0.1,value=18.0,step=0.1)
        engine=b.number_input("Engine (cc)",min_value=1.0,value=1200.0,step=50.0)
        max_power=c.number_input("Max power (bhp)",min_value=0.1,value=80.0,step=5.0)
        a,b,c=st.columns(3)
        seats=a.selectbox("Seats",sorted(df["seats"].dropna().astype(int).unique()),index=list(sorted(df["seats"].dropna().astype(int).unique())).index(5))
        torque_nm=b.number_input("Torque (Nm)",min_value=0.1,value=150.0,step=5.0)
        torque_rpm=c.number_input("Torque RPM",min_value=1.0,value=2500.0,step=100.0)
        submitted=st.form_submit_button("Predict Price")

    if submitted:
        age=2020 - year
        car=pd.DataFrame([{"year":year,"km_driven":km_driven,"fuel":fuel,"seller_type":seller_type,"transmission":transmission,"owner":owner,"mileage":mileage,"engine":engine,"max_power":max_power,"seats":seats,"mileage_unit":mileage_unit,"torque_nm":torque_nm,"torque_rpm":torque_rpm,"brand":brand,"model":model,"age_squared":age**2,"km_per_year":km_driven/(age + 1),"power_to_engine":max_power/engine}],columns=df.columns)
        show_predictions(car)


if __name__=="__main__":
    render()
