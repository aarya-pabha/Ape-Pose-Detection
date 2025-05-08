# Ape Pose Detection

Accurate pose estimation in non-human primates offers a powerful, non-invasive tool for understanding animal behavior, yet remains a challenging task due to species variability, occlusion, and the limited availability of annotated datasets. This project explores deep learning approaches—including CNNs, ResNet variants, and Vision Transformers—for multi-ape keypoint detection using the OpenApePose dataset. We progressively enhance model performance through architectural refinement, heatmap supervision, and transfer learning. Our final model, a fine-tuned ViTPose, achieves over 93% accuracy using the PCK@0.2 metric, significantly outperforming convolutional baselines.

## Features

- Support for training and evaluation on the OpenApePose dataset
- Custom baseline CNN architecture for keypoint detection
- ResNet and ResNeXt backbone variants
- Transformer-based ViTPose model fine-tuning
- Keypoint visualization and PCK evaluation metrics

## Dataset

The [OpenApePose](https://www.kaggle.com/datasets/shubhamm1729/openapepose-medium/data) dataset is used for training and evaluation. It consists of annotated ape images with 16 keypoints per individual and is split into training, validation, and test sets.

## Models
Trained models are available at the following link: [Models](https://indiana-my.sharepoint.com/personal/ampabha_iu_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fampabha%5Fiu%5Fedu%2FDocuments%2FCV%20Project&ga=1)

## Training

To train a model:

1. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
2. Run the model you want to train:
   ```bash
   python resnet/train.py
## Running the Code

Follow these steps to train, evaluate, and run inference on the model:

1. **Clone the repository** to your local system or directly into a Kaggle environment:

   ```bash
   git clone https://github.iu.edu/sk213/cv-apes.git
2. Open the OpenApePose dataset link on Kaggle: [OpenApePose](https://www.kaggle.com/datasets/shubhamm1729/openapepose-medium/data)

3. Start a GPU-enabled Kaggle Notebook session from the dataset page.

4. Copy the model training scripts (e.g., resnet/train.py) into the Kaggle notebook and run them to start training.

5. Evaluate the trained model by running the evaluation script:

   ```bash
   python model_evaluation/evaluation.py
6. Visualize keypoint predictions by running the inference script:

   ```bash
   python inference/inference.py

## ViTPose+ Fine-Tuning on OpenApePose Dataset

### Overview

The Jupyter notebook (`vitpose-model-ape-dataset.ipynb`) demonstrates how to fine-tune the `usyd-community/vitpose-plus-base` model from Hugging Face Transformers for keypoint detection on the OpenApePose dataset. It includes steps for data preparation, model loading, training, validation (using PCK metric), checkpoint saving, and visualizing predictions on test images.

### Prerequisites

1.  **Environment:** The notebook was made on a GPU enabled internet turned on Kaggle environment so run it on that.
2.  **Libraries:** Install the required libraries by running the second cell in the notebook:
    ```bash
    pip install -U pip --quiet
    pip install transformers datasets accelerate evaluate Pillow requests
    ```
3.  **Dataset:** You need the OpenApePose dataset (medium version used in the notebook). The notebook expects the dataset to be structured as follows (adjust paths in Cell 2 if your structure differs):
    ```
    /kaggle/input/openapepose-medium/data_refined_medium/
    ├── annotations/
    │   ├── oap_train.json
    │   ├── oap_val.json
    │   └── oap_test.json
    ├── train/
    │   └── [image_files.JPG]
    ├── val/
    │   └── [image_files.JPG]
    └── test/
        └── [image_files.JPG]
    ```
    * Make sure the `dataset_input_dir` variable in Cell 2 points to the correct base directory (`/kaggle/input/openapepose-medium/data_refined_medium` in the notebook).

### Setup (Cells 1 & 2)

1.  **Run Cell 1:** This imports necessary libraries and sets up the device (GPU or CPU).
2.  **Run Cell 2:** This cell defines crucial paths and parameters:
    * Verify `dataset_input_dir` and other paths match your dataset location.
    * Adjust `NUM_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE` if needed.
    * `output_dir` specifies where trained model checkpoints will be saved (`/kaggle/working/vitpose-plus-oap-finetuned` by default).

### Data Preparation (Cell 3)

* **Run Cell 3:** This cell loads the `VitPoseImageProcessor`, defines the `OAPJSONPoseDataset` class for loading annotations and images, generates target heatmaps, creates PyTorch Datasets (`train_dataset`, `val_dataset`, `test_dataset`), and sets up the DataLoaders (`train_dataloader`, `val_dataloader`, `test_dataloader`).

### Model Loading (Cell 4)

* **Run Cell 4:** This loads the pre-trained `VitPoseForPoseEstimation` model, modifies its head for the `NUM_KEYPOINTS` (16 for OpenApePose), wraps it with `nn.DataParallel` if multiple GPUs are detected, and moves it to the appropriate device.

### Training (Cells 5 & 6)

1.  **Run Cell 5:** Defines the optimizer (AdamW) and loss function (MSELoss). It also defines the `calculate_pck` function used for evaluation during training and validation.
2.  **Run Cell 6:** Executes the main training loop:
    * For each epoch:
        * Performs a training phase on `train_dataloader`, calculating loss and backpropagating gradients.
        * Calculates and logs training loss and PCK@0.2 per batch and epoch average.
        * Performs a validation phase on `val_dataloader`, calculating validation loss and PCK@0.2.
        * Saves a model checkpoint (`.pth` file containing the model's `state_dict`) to the `output_dir` after each epoch.
    * Ensure you have enough disk space in `/kaggle/working/` (or adjust `output_dir`) for the checkpoints.

### Evaluation & Visualization (Cell 7)

This cell allows you to load a trained checkpoint and visualize its predictions on a specific image from the test set. **It can be run independently without training**, provided the necessary variables from Cells are initialzed up till cell 5 and you have loaded a compatible .pth model checkpoint.

1.  **Configure Visualization:**
    * Set `TEST_INDEX` to the index of the image you want to visualize from the test JSON file.
    * Set `checkpoint_model` to the full path of the specific `.pth` checkpoint file you want to load (e.g., `/kaggle/input/vitposelargedataset/transformers/default/1/epoch_10_model.pth` or a path within your `/kaggle/working/vitpose-plus-oap-finetuned/` directory if you just trained it).
    * Adjust `KEYPOINT_INDEX_TO_VIS` to select which keypoint's heatmap to display.
    * Ensure `test_json_path` and `test_img_dir` point to the correct test annotations and images.
2.  **Run Cell 7:**
    * Displays a side-by-side comparison of the predicted vs. target heatmap for the chosen `KEYPOINT_INDEX_TO_VIS`.
    * Displays the original image with ground truth (blue) and predicted (red) keypoints overlaid.