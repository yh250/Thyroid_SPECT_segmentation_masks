import cv2
import numpy as np
import os
import glob
import random


def generate_improved_mask(image_path, top_crop_ratio=0.30, max_nodules=3, min_area=50):
    """Generates a mask using K-Means Clustering to separate tissue from noise."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None

    # 1. Salivary Crop (Black out the top region)
    height, width = img.shape
    cutoff_y = int(height * top_crop_ratio)
    working_img = img.copy()
    working_img[:cutoff_y, :] = 0

    # 2. Stronger Median Blur to smooth the salt-and-pepper scatter
    blurred = cv2.medianBlur(working_img, 7)

    # 3. K-MEANS CLUSTERING
    # Flatten the image into a 1D array of pixels for the algorithm
    pixel_values = blurred.reshape((-1, 1))
    pixel_values = np.float32(pixel_values)

    # Define K-Means criteria (stop after 100 iterations or when moving by less than 0.2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)

    # We want 3 clusters: Black Space, Tissue Scatter, and Hot Thyroid
    k = 3
    _, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    # Find which of the 3 clusters has the highest brightness (center value)
    brightest_cluster_idx = np.argmax(centers)

    # Create a blank mask and fill ONLY the pixels belonging to the brightest cluster
    mask = np.zeros_like(labels, dtype=np.uint8)
    mask[labels == brightest_cluster_idx] = 255

    # Reshape the 1D array back into our 2D image shape
    mask = mask.reshape((height, width))

    # 4. Morphological Cleanup (Break bridges, fill tiny holes)
    bridge_breaker_kernel = np.ones((5, 5), np.uint8)
    small_kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, bridge_breaker_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small_kernel)

    # 5. Keep Top-N Largest Components (Multi-nodule support)
    num_labels, comp_labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final_mask = np.zeros_like(mask)

    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        sorted_indices = np.argsort(areas)[::-1]
        top_indices = sorted_indices[:max_nodules]

        for idx in top_indices:
            actual_label = idx + 1
            if stats[actual_label, cv2.CC_STAT_AREA] > min_area:
                final_mask[comp_labels == actual_label] = 255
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