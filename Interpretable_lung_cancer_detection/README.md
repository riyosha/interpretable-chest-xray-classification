# Interpretable Lung Cancer Detection (Grad-CAM Exploration)

This repository contains code and resources for experimenting with **Grad-CAM** visualizations on deep learning models for lung cancer detection using chest X-ray images. The main goal is to explore and understand how Grad-CAM can provide interpretability for vision models, rather than to achieve state-of-the-art classification performance.

## Project Overview

- **Data:**  
  Uses a subset of the NIH Chest X-ray dataset, filtered to include only three exclusive classes: `No Finding`, `Mass`, and `Nodule`. The data is split into patient-aware train, validation, and test sets under `nih_exclusive_split/`.

- **Model Training:**  
  Several standard CNN architectures (ResNet18, DenseNet121, EfficientNet-B2) are trained on the dataset. The focus is on building a pipeline that supports interpretability, not on maximizing accuracy.

- **Model Evaluation & Explainability:**  
  The notebook `03_model_evaluation.ipynb` demonstrates how to use Grad-CAM to visualize which regions of the X-ray images the models focus on when making predictions. This helps open the "black box" and provides insights into model decision-making.

## Folder Structure

- `01_data_ingestion.ipynb` – Data download, filtering, and splitting.
- `02_model_training.ipynb` – Model training and fine-tuning.
- `03_model_evaluation.ipynb` – Model evaluation and Grad-CAM visualization.
- `nih_exclusive_split/` – Processed dataset, split by class and train/val/test.
- `model/` – Saved model weights.
- `utils.py` – Utility functions for data handling and modeling.
- `Data_Entry_2017.csv` – Metadata for the NIH dataset.

## Notes

- **Model performance is not the main focus**; the aim is to illustrate how Grad-CAM can be used to interpret model predictions on medical images.
- The code and notebooks are intended for experimentation and learning about model interpretability in computer vision.

---