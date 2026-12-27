import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from Models import DenseNet121
from Preprocessing import normalize_image


def list_weights(folder='ModelWeights'):
    '''
    Find the trained weights that can be used
    Inputs : folder --> folder of the weights
    Outputs: names of the .pth files, the newest first
    '''
    if not os.path.isdir(folder):
        return []

    names = [name for name in os.listdir(folder) if name.endswith('.pth')]
    return sorted(names, key=lambda name: os.path.getmtime(os.path.join(folder, name)), reverse=True)


def load_model(weights_path, device='cpu'):
    '''
    Build DenseNet-121 and load the trained weights
    Inputs : weights_path --> path of the .pth file saved by fit
    Outputs: model --> ready for prediction
    '''
    model = DenseNet121(pretrained=False).build_model()
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))

    return model.to(device).eval()


def decode_image(file_bytes):
    '''
    Read an uploaded image
    Inputs : file_bytes --> content of the PNG or JPG file
    Outputs: image --> grayscale image with the original size, uint8
             warnings --> list of reasons why it may not be a suitable chest X-ray
    '''
    data = np.frombuffer(file_bytes, dtype=np.uint8)
    # Grayscale is decoded in the same way as read_image, the color image is only for the checks
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if len(data) else None
    if image is None:
        raise ValueError("Can not read this file as an image")

    color = cv2.imdecode(data, cv2.IMREAD_COLOR).astype(np.int16)
    height, width = image.shape

    warnings = []
    if np.mean(color.max(axis=2) - color.min(axis=2)) > 10:
        warnings.append("The image has colors, but X-rays are grayscale.")
    if min(height, width) < 224:
        warnings.append(f"The image is small ({width} x {height}), at least 224 x 224 is needed.")
    if max(height, width) / min(height, width) > 1.5:
        warnings.append("The image is much longer in one direction than a chest X-ray.")
    if image.std() < 10:
        warnings.append("The image has almost no contrast.")

    return image, warnings


def predict(model, image, img_size=224):
    '''
    Predict one X-ray and show where the model looked (Grad-CAM)
    Inputs : model --> output of load_model
             image --> grayscale image, uint8
    Outputs: score --> output of the model between 0 (normal) and 1 (cardiomegaly)
             heatmap --> (img_size, img_size) between 0 and 1, high where the image supports cardiomegaly
    '''
    device = next(model.parameters()).device
    # Must be the same preprocessing as the validation data
    resized = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(normalize_image(resized)).unsqueeze(0).to(device)

    # Same steps as the forward of DenseNet-121, but the last feature maps are kept for Grad-CAM
    with torch.enable_grad():
        features = F.relu(model.features(x))
        logit = model.classifier(torch.flatten(F.adaptive_avg_pool2d(features, 1), 1))
        gradients = torch.autograd.grad(logit.sum(), features)[0]

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmap = F.relu((weights * features).sum(dim=1))[0].detach().cpu().numpy()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    heatmap = np.clip(cv2.resize(heatmap, (img_size, img_size), interpolation=cv2.INTER_LINEAR), 0, 1)

    return torch.sigmoid(logit).item(), heatmap


def overlay_heatmap(image, heatmap, alpha=0.4):
    '''
    Draw the heatmap over the X-ray
    Inputs : image --> grayscale image, uint8
             heatmap --> output of predict
             alpha --> max strength of the colors
    Outputs: RGB image with the size of the X-ray, uint8
    '''
    height, width = image.shape
    heatmap = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)
    colors = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colors = cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)

    # Places with a low value keep the original X-ray
    strength = alpha * heatmap[..., None]
    return np.uint8(image[..., None] * (1 - strength) + colors * strength)
