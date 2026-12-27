import cv2
import random
import numpy as np

# Mean and std of ImageNet, the pretrained DenseNet-121 expects inputs normalized with them
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_image(image_path, img_size=224):
    '''
    Read one X-ray and resize it to the input size of the model
    Inputs : image_path --> path of the X-ray
             img_size --> height and width of the output image
    Outputs: image --> grayscale image (img_size, img_size), uint8
    '''
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Can not read image: {image_path}")

    # INTER_AREA keeps the heart borders clean when the image is made smaller
    return cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA)


def augment_image(image, max_angle=7, max_shift=0.05, max_zoom=0.05, max_light=0.1):
    '''
    Apply small random changes on a training image. No horizontal flip is used,
    because it would move the heart to the wrong side of the chest.
    Inputs : image --> grayscale image, uint8
             max_angle --> max rotation in degrees
             max_shift --> max shift as a fraction of the image size
             max_zoom --> max zoom in/out as a fraction
             max_light --> max change of contrast and brightness as a fraction
    Outputs: image --> augmented grayscale image, uint8
    '''
    height, width = image.shape

    # Rotation, zoom and shift
    angle = random.uniform(-max_angle, max_angle)
    zoom = 1 + random.uniform(-max_zoom, max_zoom)
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, zoom)
    matrix[0, 2] += random.uniform(-max_shift, max_shift) * width
    matrix[1, 2] += random.uniform(-max_shift, max_shift) * height
    image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=0)

    # Contrast and brightness
    contrast = 1 + random.uniform(-max_light, max_light)
    brightness = random.uniform(-max_light, max_light) * 255
    image = np.clip(image * contrast + brightness, 0, 255)

    return image.astype(np.uint8)


def normalize_image(image):
    '''
    Convert a grayscale image to the input format of DenseNet-121
    Inputs : image --> grayscale image (H, W), uint8
    Outputs: image --> normalized image (3, H, W), float32
    '''
    image = image.astype(np.float32) / 255.0
    image = np.stack([image, image, image], axis=-1)  # DenseNet-121 needs 3 channels
    image = (image - IMAGENET_MEAN) / IMAGENET_STD

    return image.transpose(2, 0, 1)


def denormalize_image(image):
    '''
    Undo normalize_image, used only to show the images
    Inputs : image --> normalized image (3, H, W)
    Outputs: image --> image (H, W, 3) with values between 0 and 1
    '''
    image = np.asarray(image).transpose(1, 2, 0)

    return np.clip(image * IMAGENET_STD + IMAGENET_MEAN, 0, 1)
