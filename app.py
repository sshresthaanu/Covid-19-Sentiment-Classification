import streamlit as st
import pandas as pd
import pickle
import sklearn

st.title("Sentiment Classification")
st.image("https://crisisnlp.qcri.org/figs/geocov19_small_jpg.jpg")

with open('LogisticRegression(covid19).pickle', 'rb') as f:
    model = pickle.load(f)

data = st.text_area("Enter tweets for classification")
if st.button("Submit"):
    d = {'tweets':[data]}
    df = pd.DataFrame(d) 
    result = model.predict(df['tweets'])[0]
    st.dataframe(df)
    if result == "pos":
        st.write("This tweets represents positive sentiment.")
    elif result == "neg":
         st.write("This tweets represents negative sentiment.")
    else:
         st.write("This tweets represents neutral sentiment.")

  

