import cv2

def load_image(image_path):
    """
    Load and preprocess an image from a given path.
    :param image_path: Path to image file.
    :return: Loaded image (BGR format).
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    return image

def resize_frame(frame, width=640):
    """
    Resize a frame while maintaining aspect ratio.
    :param frame: Input image frame.
    :param width: Target width (default 640).
    :return: Resized frame.
    """
    ratio = width / frame.shape[1]
    height = int(frame.shape[0] * ratio)
    resized_frame = cv2.resize(frame, (width, height))
    return resized_frame
