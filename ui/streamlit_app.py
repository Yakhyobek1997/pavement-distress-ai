
import streamlit as st
import requests, io
from PIL import Image

st.set_page_config(page_title="PaveGuard Demo", layout="wide")
st.title("PaveGuard — Pavement Distress Detection")

backend = st.text_input("API URL", "http://localhost:3000/predict")
uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Input", use_column_width=True)
    buf = io.BytesIO()
    img.save(buf, format="PNG"); buf.seek(0)
    with st.spinner("Detecting..."):
        r = requests.post(backend, files={"file": ("img.png", buf, "image/png")})
    if r.ok:
        dets = r.json().get("detections", [])
        st.success(f"Detections: {len(dets)}")
        st.json(dets)
    else:
        st.error(r.text)
