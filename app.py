from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import streamlit as st

st.title("Klasifikasi Bunga Iris AI")

data = datasets.load_iris()
x = data.data
y = data.target

x_latih, x_uji, y_latih, y_uji = train_test_split(x, y, test_size=0.3, random_state=42)
model = DecisionTreeClassifier()
model.fit(x_latih, y_latih)

hasil_prediksi = model.predict(x_uji)
akurasi = accuracy_score(y_uji, hasil_prediksi)

st.write(f"Akurasi model: {akurasi * 100:.2f} %")
