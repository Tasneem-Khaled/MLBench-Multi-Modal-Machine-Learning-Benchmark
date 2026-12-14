
import streamlit as st

from tabs.tab_numerical import render as numerical_render
from tabs.tab_image import render as image_render
from tabs.tab_text import render as text_render


st.set_page_config(
    page_title="MLBench",
    page_icon="🤖",
    layout="wide"
)


def main():

    st.sidebar.title("MLBench")
    st.sidebar.write("Machine Learning Benchmark")

    page = st.sidebar.radio(
        "Select a section",
        ["Home", "Numerical Data", "Image Data", "Text Data"]
    )

    if page == "Home":

        st.title("Welcome to MLBench")

        st.write(
            "This project explores machine learning models "
            "using three different types of data."
        )

        st.divider()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Numerical Data")
            st.write("Car price prediction.")

        with col2:
            st.subheader("Image Data")
            st.write("Image classification.")

        with col3:
            st.subheader("Text Data")
            st.write("Spam detection and text classification.")

    elif page == "Numerical Data":
        numerical_render()

    elif page == "Image Data":
        image_render()

    elif page == "Text Data":
        text_render()


if __name__ == "__main__":
    main()
