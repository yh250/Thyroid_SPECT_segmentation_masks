# Thyroid SPECT Segmentation Masks

This repository contains a collection of Python scripts developed for the segmentation and masking of Thyroid SPECT images. These tools utilize various computer vision and clustering techniques to isolate regions of interest.

## Main Scripts
The following scripts are the primary tools for the segmentation pipeline:

* **`K-means_clustering_batch_mask.py`**: Performs batch segmentation using K-means clustering to differentiate between tissue types based on pixel intensity distributions.
* **`intensity_based_batch_mask.py`**: A robust masking tool that utilizes global or adaptive thresholding to isolate thyroid structures.
* **`multi_blob_batch_clip_mask_v1.py`**: Specialized for handling scans with multiple active regions, allowing for precise clipping and masking of individual blobs.

---

## Auxiliary Experiments
The remaining files in this repository are variations, experimental iterations, or auxiliary scripts used during the development process:

* `batch_clip_mask.py`
* `batch_mask_window.py`
* `batchmask.py`
* `perfilemask.py`

These files are kept for reference but may not represent the final optimized logic found in the main scripts.

## Getting Started
1. Ensure you have the necessary dependencies installed (e.g., `opencv-python`, `numpy`, `scikit-learn`).
2. Place your SPECT image data in the designated input directory.
3. Run any of the **Main Scripts** to begin the batch processing.

>[!NOTE]
> The code is written to visualize the masks in Windows. Adjust to save them in specific folders for further processing 
