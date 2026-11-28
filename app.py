import streamlit as st
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import vgg19
model=load_model("dog_cat_vgg19.keras")
st.title("Dog Cat Classifier")
st.info("**Note:** Pretrained Model is used VGG19 using transfer learning")
st.divider()
image=st.file_uploader("Upload Image:",type=["jpg","png","jpeg"])
def classify(image_1):
  img=Image.open(image_1).resize((224,224))
  img=np.array(img)
  img=vgg19.preprocess_input(img)
  pred=model.predict(img.reshape(1,224,224,3))
  if pred<0.5:
    return ("Cat")
  else:
    return ("Dog")
if image:
  st.image(image,caption="Uploaded Image",width=200)
  class_name=classify(image)
  container=st.container(border=True)
  container.success(f"Prediction: {class_name}")