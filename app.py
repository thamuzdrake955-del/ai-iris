import streamlit as st
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.title("🌸 Klasifikasi Bunga Iris AI")

# Muat dataset & latih model
data = datasets.load_iris()
X = data.data
y = data.target
nama_kelas = data.target_names

X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=42)
model = DecisionTreeClassifier()
model.fit(X_latih, y_latih)

# Tampilkan akurasi
akurasi = accuracy_score(y_uji, model.predict(X_uji))
st.info(f"🎯 Akurasi model: **{akurasi * 100:.2f}%**")

st.subheader("📐 Masukkan Ukuran Bunga")
st.caption("Isi panjang & panjang kelopak bunga dalam sentimeter")

# Input dari pengguna
sl = st.number_input("Panjang kelopak luar (cm)", min_value=0.0, max_value=10.0, value=5.0, step=0.1)
sw = st.number_input("Lebar kelopak luar (cm)", min_value=0.0, max_value=10.0, value=3.0, step=0.1)
pl = st.number_input("Panjang kelopak dalam (cm)", min_value=0.0, max_value=10.0, value=4.0, step=0.1)
pw = st.number_input("Lebar kelopak dalam (cm)", min_value=0.0, max_value=10.0, value=1.3, step=0.1)

# Tombol prediksi
if st.button("🔍 Prediksi Jenis Bunga"):
    hasil = model.predict([[sl, sw, pl, pw]])[0]
    nama_bunga = nama_kelas[hasil]
    st.success(f"✅ Bunga ini kemungkinan besar adalah: **{nama_bunga.upper()}**")
