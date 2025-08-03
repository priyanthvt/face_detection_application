import streamlit as st
from PIL import Image
import torch
import os

st.set_page_config(page_title="YOLOv5 Face Detection", layout="centered")

def home():
    st.title("Face Detection Application")
    st.write("This application uses a custom-trained YOLOv5 model to detect faces in uploaded images")
    if st.button("Go to Face Detection"):
        st.session_state.page = "detect"
        st.rerun()

def detect_faces():
    st.title("Face Detection")
    st.write("Upload an image to detect faces using your trained YOLOv5 model")

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        with st.spinner("Running face detection..."):
            results = model(image)
            num_faces = results.xyxy[0].shape[0]

        st.image(results.render()[0], caption="Detected Faces", use_container_width=True)
        st.success(f"Detected {num_faces} face(s) in the image.")

    if st.button("Back to Home"):
        st.session_state.page = "home"
        st.rerun()

@st.cache_resource
def load_model():
    model_path = r"E:\Priyanth\AIML\Project\FaceDetection\FaceDetectionVScode\yolov5\runs\train\face_detect\weights\best.pt"
    model = torch.hub.load("ultralytics/yolov5", "custom", path=model_path, force_reload=True)
    return model

model = load_model()

if "page" not in st.session_state:
    st.session_state.page = "home"

if st.session_state.page == "home":
    home()
elif st.session_state.page == "detect":
    detect_faces()


