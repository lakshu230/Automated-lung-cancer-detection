import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.applications.inception_resnet_v2 import preprocess_input



model = tf.keras.models.load_model("final_optimized_inception.keras")



class_names = ['lung_aca', 'lung_n', 'lung_scc']



st.title(" Lung Cancer Detection System")
st.write("Upload a Lung Histopathology Image")


uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])



def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img



def is_lung_image(image):
    img = np.array(image)

    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    # Pink/Purple range (histopathology colors)
    lower = np.array([120, 50, 50])
    upper = np.array([170, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    color_ratio = np.sum(mask > 0) / (img.shape[0] * img.shape[1])

    # Texture check using edges
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    edge_ratio = np.sum(edges > 0) / (img.shape[0] * img.shape[1])

    # FINAL DECISION
    return (color_ratio > 0.15) and (edge_ratio > 0.05)



if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_column_width=True)

  
    if not is_lung_image(image):
        st.error(" This is NOT a lung histopathology image")
    
    else:
        st.success(" Valid Lung Tissue Image Detected")

      
        img_array = preprocess_image(image)

        prediction = model.predict(img_array)[0]

        confidence = np.max(prediction)
        predicted_class = class_names[np.argmax(prediction)]

        
        if confidence < 0.7:
            st.warning(" Low confidence — Image may not be valid lung tissue")
        else:
            st.subheader(" Prediction Result")

            st.success(f"Prediction: {predicted_class.upper()}")
            st.write(f"Confidence: {confidence*100:.2f}%")

          
            st.subheader(" Class Probabilities")

            for i, cls in enumerate(class_names):
                st.write(f"{cls}: {prediction[i]*100:.2f}%")