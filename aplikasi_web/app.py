import streamlit as st
from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title="Periksa Daun Tomat", page_icon="🍅")

@st.cache_resource
def load_model():
    return YOLO(str(Path(__file__).parent / "best.pt"))

st.title("Periksa daun tomat")
st.write("Unggah atau foto satu daun dengan cahaya cukup. Model akan menandai penyakit yang dikenali.")

conf = st.sidebar.slider("Batas keyakinan", 0.05, 0.95, 0.25, 0.05)
source = st.radio("Sumber gambar", ["Unggah file", "Kamera"], horizontal=True)
if source == "Unggah file":
    file = st.file_uploader("Gambar daun", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Ambil foto daun")

if file:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    result = load_model().predict(img, conf=conf, verbose=False)[0]
    st.image(result.plot()[..., ::-1].copy(), caption="Hasil deteksi")
    if len(result.boxes) == 0:
        st.warning("Tidak ada yang terdeteksi. Coba foto lebih dekat atau turunkan batas keyakinan.")
    else:
        st.table([{"Kelas": result.names[int(b.cls)], "Keyakinan": f"{float(b.conf):.1%}"}
                  for b in result.boxes])
