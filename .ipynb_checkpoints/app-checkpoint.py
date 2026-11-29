import streamlit as st 
from predict_page import show_predict_page
from explore_page import show_explore_page

st.set_page_config(
    page_title="cable fault detector",
    page_icon="⏳",
    layout="centered"
)

st.sidebar.title("≣ Explore or Predict")
page = st.sidebar.selectbox(" ", ('Predict','Explore'))
st.sidebar.markdown("The PV system represents a low-power standalone solar panel setup (e.g., 12V–24V system)")
st.sidebar.info("### Created by: *Nasiru Adamu Jarmai*")

if page == "Predict":
    show_predict_page()
else:
    show_explore_page()
