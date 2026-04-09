import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import glob


def generate_improved_mask(image_path, threshold_multiplier=1.1):
    # 1. Load the image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None

    # 2. Lighter Blur to preserve nodule edges (changed from 5x5 to 3x3)
    blurred = cv2.GaussianBlur(img, (3, 3), 0)

    # 3. Calculate Otsu's threshold value, but don't apply it yet
    ret, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Apply the multiplier to make the mask tighter (preventing "fat" masks)
    tight_threshold = min(255, ret * threshold_multiplier)
    _, mask = cv2.threshold(blurred, tight_threshold, 255, cv2.THRESH_BINARY)

    # 5. Morphological Operations (reduced kernel to 3x3 to save fine details)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 6. Keep only the largest connected component
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        final_mask = np.zeros_like(mask)
        final_mask[labels == largest_label] = 255
    else:
        final_mask = mask

    return img, final_mask


def batch_visualize_masks(image_folder, num_samples=5):
    # Get all image paths in the directory (adjust extensions if needed)
    all_images = glob.glob(os.path.join(image_folder, '*.[pj][np][g]'))  # matches .png, .jpg, .jpeg

    if len(all_images) == 0:
        print("No images found in the specified folder.")
        return

    # Select random samples
    samples = random.sample(all_images, min(num_samples, len(all_images)))

    # Set up the plot grid
    fig, axes = plt.subplots(len(samples), 2, figsize=(10, 4 * len(samples)))
    fig.suptitle("Batch Mask Evaluation (Tightened)", fontsize=16)

    for i, img_path in enumerate(samples):
        original, mask = generate_improved_mask(img_path, threshold_multiplier=1.1)

        # Handle cases where we have fewer than 2 samples (axes is 1D)
        ax_orig = axes[i, 0] if len(samples) > 1 else axes[0]
        ax_mask = axes[i, 1] if len(samples) > 1 else axes[1]

        ax_orig.imshow(original, cmap='magma')
        ax_orig.set_title(f"Original: {os.path.basename(img_path)}")
        ax_orig.axis('off')

        ax_mask.imshow(mask, cmap='gray')
        ax_mask.set_title("Generated Mask")
        ax_mask.axis('off')

    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.show()


# --- Execution ---
# Replace this with the path to your MNG training folder
mng_folder_path = '/Users/harshyadav/Desktop/pythonProject/Remote/Database/wetransfer_du_original-zip_2025-05-31_0415/DU_original/MNG'
batch_visualize_masks(mng_folder_path, num_samples=10)