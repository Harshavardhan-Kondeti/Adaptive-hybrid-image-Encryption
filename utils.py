import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def to_uint8(x):
    """Converts a numpy array to uint8, clipping values between 0 and 255."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)

def show_images(images, titles, ncols=3, figsize=(18, 10), save_path=None):
    """Displays a list of images with titles."""
    rows = int(np.ceil(len(images) / ncols))
    fig, axs = plt.subplots(rows, ncols, figsize=figsize)
    # Handle case where there is only one row or column
    if rows * ncols == 1:
        axs = [axs]
    else:
        axs = axs.ravel()

    for i, (img, title) in enumerate(zip(images, titles)):
        if i < len(axs):
            axs[i].imshow(img)
            axs[i].set_title(title)
            axs[i].axis("off")
            
    # Turn off unused subplots
    for j in range(i + 1, len(axs)):
        axs[j].axis("off")
        
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def load_image(path):
    """Loads an image and converts it to a uint8 numpy array (RGB)."""
    try:
        # The 'RGB' conversion ensures the image is 3 channels, even if it was grayscale
        return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    except FileNotFoundError:
        print(f"Error: Image file not found at {path}")
        return None
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

def save_image(arr, path):
    """Saves a numpy array as an image file."""
    try:
        Image.fromarray(arr).save(path)
    except Exception as e:
        print(f"Error saving image to {path}: {e}")