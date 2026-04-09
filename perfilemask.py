import cv2
import numpy as np
import matplotlib.pyplot as plt


def generate_thyroid_mask(image_path):
    # 1. Load the image in grayscale
    # If your scans are DICOM, you'll need pydicom to extract the pixel_array first
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print("Error: Image not found.")
        return None

    # 2. Apply Gaussian Blur to reduce SPECT noise
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # 3. Otsu's Thresholding
    # This automatically finds the best threshold value
    ret, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Morphological Operations
    kernel = np.ones((5, 5), np.uint8)
    # Closing: Fills holes (important for MNG cold nodules)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Opening: Removes small background noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 5. Keep only the largest connected component (the Thyroid)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if num_labels > 1:
        # Sort by area (index 4 in stats) and skip the background (index 0)
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        final_mask = np.zeros_like(mask)
        final_mask[labels == largest_label] = 255
    else:
        final_mask = mask

    return img, final_mask


# --- Execution and Visualization ---
image_file = '/Users/harshyadav/Desktop/pythonProject/Remote/Database/wetransfer_du_original-zip_2025-05-31_0415/DU_original/MNG/94.png'  # Replace with your file
original, generated_mask = generate_thyroid_mask(image_file)

if original is not None:
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original SPECT")
    plt.imshow(original, cmap='magma')

    plt.subplot(1, 2, 2)
    plt.title("Generated Mask")
    plt.imshow(generated_mask, cmap='gray')
    plt.show()