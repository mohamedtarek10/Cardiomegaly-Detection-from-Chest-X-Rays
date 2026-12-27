import os
import streamlit as st
from Inference import list_weights, load_model, decode_image, predict, overlay_heatmap

WEIGHTS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ModelWeights')


# modified_time is used only to load the file again when a new training overwrites it
@st.cache_resource(max_entries=2, show_spinner="Loading the model...")
def get_model(weights_path, modified_time):
    return load_model(weights_path)


st.set_page_config(page_title="Cardiomegaly Detection", layout="wide")
st.title("Cardiomegaly Detection from Chest X-Rays")
st.warning("For education only. This app must not be used for medical diagnosis.")

# Settings
st.sidebar.header("Settings")
weights_names = list_weights(WEIGHTS_FOLDER)
if not weights_names:
    st.error("No .pth files were found in the ModelWeights folder. Train the model first.")
    st.stop()

weights_name = st.sidebar.selectbox("Model weights", weights_names,
                                    help="The .pth files in the ModelWeights folder, the newest first")
threshold = st.sidebar.slider("Threshold", 0.05, 0.95, 0.50, 0.01,
                              help="A lower threshold misses fewer cardiomegaly cases, but gives more false alarms")
show_heatmap = st.sidebar.checkbox("Show heatmap", value=True)

# Model
weights_path = os.path.join(WEIGHTS_FOLDER, weights_name)
try:
    model = get_model(weights_path, os.path.getmtime(weights_path))
except Exception as error:
    st.error(f"Can not load {weights_name}. It may be still saving, or it is not from this DenseNet-121 model.")
    st.caption(f"{type(error).__name__}: {str(error)[:300]}")
    st.stop()

# X-ray
file = st.file_uploader("Upload a frontal chest X-ray", type=['png', 'jpg', 'jpeg'])
if file is None:
    st.stop()

try:
    image, warnings = decode_image(file.getvalue())
except ValueError as error:
    st.error(str(error))
    st.stop()

for message in warnings:
    st.warning(f"{message} The result may be wrong.")

# Result
score, heatmap = predict(model, image)

if score >= threshold:
    st.error(f"### Cardiomegaly detected\nModel score {score:.3f}, threshold {threshold:.2f}")
else:
    st.success(f"### No cardiomegaly detected\nModel score {score:.3f}, threshold {threshold:.2f}")
st.caption(f"Weights: {weights_name}. The score is not the percentage of risk. "
           "The model does not check for other diseases.")

left, right = st.columns(2)
left.image(image, caption="Uploaded X-ray", width='stretch')
if show_heatmap:
    # The heatmap is empty when nothing in the image supports cardiomegaly
    caption = ("Red areas push the model most towards cardiomegaly" if heatmap.max() > 0
               else "Empty heatmap: no area pushes the model towards cardiomegaly")
    right.image(overlay_heatmap(image, heatmap), width='stretch', caption=caption)
