import cv2
import numpy as np
import os
import glob
import random


def generate_improved_mask(image_path, threshold_multiplier=1.1, top_crop_ratio=0.25):
    """Generates a tighter binary mask, ignoring salivary glands at the top."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Warning: Could not load image at {image_path}")
        return None, None

    # --- NEW: The Salivary Crop ---
    # Zero out the top portion of the image where salivary glands usually sit.
    # top_crop_ratio=0.25 means we black out the top 25% of the image.
    height, width = img.shape
    cutoff_y = int(height * top_crop_ratio)

    # Create a working copy so we don't destroy the original image for visualization
    working_img = img.copy()
    working_img[:cutoff_y, :] = 0
    # ------------------------------

    # Apply blur to the cropped working image
    blurred = cv2.GaussianBlur(working_img, (3, 3), 0)

    # Calculate Otsu's threshold on the image WITHOUT the salivary glands
    ret, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Apply the multiplier to make the mask tighter
    tight_threshold = min(255, ret * threshold_multiplier)
    _, mask = cv2.threshold(blurred, tight_threshold, 255, cv2.THRESH_BINARY)

    # Morphological Operations
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Keep only the largest connected component
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if num_labels > 1:
        # Index 0 is the background, so we look at the rest
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        final_mask = np.zeros_like(mask)
        final_mask[labels == largest_label] = 255
    else:
        final_mask = mask

    # Return the ORIGINAL untouched image for viewing, but the mask generated from the cropped version
    return img, final_mask

def script_mask_viewer(image_folder, num_samples=None):
    """Opens an interactive OpenCV window to scroll through generated masks."""
    all_images = glob.glob(os.path.join(image_folder, '*.[pj][np][g]'))

    if not all_images:
        print(f"No images found in {image_folder}. Please check the path.")
        return

    # --- NEW: Limit the number of scans to review ---
    if num_samples is not None:
        # Make sure we don't ask for more images than actually exist
        actual_samples = min(num_samples, len(all_images))
        all_images = random.sample(all_images, actual_samples)
        print(f"Randomly selected {actual_samples} images for review.")
    else:
        print(f"Loaded all {len(all_images)} images.")
    # ------------------------------------------------

    print("Controls: Press 'n' for Next, 'q' to Quit.")

    window_name = "SPECT Mask Viewer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    for img_path in all_images:
        original, mask = generate_improved_mask(img_path, threshold_multiplier=1.1)

        if original is None:
            continue

        orig_colored = cv2.applyColorMap(original, cv2.COLORMAP_MAGMA)
        mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        cv2.putText(orig_colored, "Original (Magma)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(mask_colored, "Generated Mask", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        combined = np.hstack((orig_colored, mask_colored))
        cv2.imshow(window_name, combined)

        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('n'):
                break
            elif key == ord('q'):
                cv2.destroyAllWindows()
                return

    print("Finished viewing selected images.")
    cv2.destroyAllWindows()


# ==========================================
# EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    mng_folder_path = '/Users/harshyadav/Desktop/pythonProject/Remote/Database/wetransfer_du_original-zip_2025-05-31_0415/DU_original/MNG'
    # NEW: Pass the number of images you want to check here
    script_mask_viewer(mng_folder_path, num_samples=20)