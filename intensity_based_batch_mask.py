import cv2
import numpy as np
import os
import glob
import random


def generate_improved_mask(image_path, threshold_ratio=0.25, top_crop_ratio=0.30, max_nodules=3, min_area=50):
    """Generates a mask using Max-Intensity Thresholding to ignore severe background scatter."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None

    # 1. Salivary Crop (Black out the top region)
    height, width = img.shape
    cutoff_y = int(height * top_crop_ratio)
    working_img = img.copy()
    working_img[:cutoff_y, :] = 0

    # 2. Median Blur (Excellent for removing nuclear scatter "fuzz")
    # Kernel size 5 is strong enough to smooth scatter without losing nodule shapes
    blurred = cv2.medianBlur(working_img, 5)

    # 3. NEW: Maximum Intensity Percentage Thresholding
    # Find the brightest pixel (hottest tracer uptake)
    max_intensity = np.max(blurred)

    # Set threshold at a percentage of the max (e.g., 25%)
    tight_threshold = max_intensity * threshold_ratio

    # Apply the hard threshold
    _, mask = cv2.threshold(blurred, tight_threshold, 255, cv2.THRESH_BINARY)

    # 4. Morphological Operations
    bridge_breaker_kernel = np.ones((5, 5), np.uint8)
    small_kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, bridge_breaker_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small_kernel)

    # 5. Keep the Top-N Largest Components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final_mask = np.zeros_like(mask)

    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        sorted_indices = np.argsort(areas)[::-1]
        top_indices = sorted_indices[:max_nodules]

        for idx in top_indices:
            actual_label = idx + 1
            blob_area = stats[actual_label, cv2.CC_STAT_AREA]

            if blob_area > min_area:
                final_mask[labels == actual_label] = 255
    else:
        final_mask = mask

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
        original, mask = generate_improved_mask(img_path)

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