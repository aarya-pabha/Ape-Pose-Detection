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