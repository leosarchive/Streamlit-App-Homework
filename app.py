import streamlit as st
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.io import read_image
import torch

st.header("Image Classifier")
st.write("Upload an image")

file = st.file_uploader("Choose image", type=["jpg", "jpeg", "png"])

if file is not None:
    
    with open("image.jpg", "wb") as f:
        f.write(file.getbuffer())
    
    st.image(file)
    
    st.write("Analyzing...")
    
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.eval()
    
    preprocess = weights.transforms()
    img = read_image("image.jpg")
    batch = preprocess(img).unsqueeze(0)
    
    prediction = model(batch).squeeze(0).softmax(0)
    class_id = prediction.argmax().item()
    name = weights.meta["categories"][class_id]
    confidence = prediction[class_id].item()
    
    st.write(f"Prediction: {name}")
    st.write(f"Confidence: {confidence:.2%}")
