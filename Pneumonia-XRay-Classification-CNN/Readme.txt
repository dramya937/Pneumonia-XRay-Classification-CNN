Pneumonia Detection from Chest X-Ray Images using PyTorch

This project uses transfer learning with ResNet-18 to classify chest X-ray images as either Normal or Pneumonia. 
It provides a fast, automated way to assist in pneumonia screening using deep learning.

Steps to Run:

1. Install dependencies:
   pip install -r requirements.txt

2. Download the dataset:
   Use the Kaggle Chest X-Ray Pneumonia dataset: 
   https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

   Place the dataset under the `data/` folder with this structure:

   data/
   ├── train/
   │   ├── NORMAL/
   │   └── PNEUMONIA/
   ├── val/
   │   ├── NORMAL/
   │   └── PNEUMONIA/
   └── test/
       ├── NORMAL/
       └── PNEUMONIA/

3. Train the model:
   python train_xray.py

4. Predict on an image:
   python predict.py --image_path your_image.jpg

Folder Structure:

Pneumonia-XRay-Classification/
├── README.md
├── requirements.txt
├── train_xray.py
├── predict.py
├── .gitignore
├── data/.gitkeep
├── models/.gitkeep
└── notebooks/

- data/ → Place dataset here
- models/ → Stores trained model weights (xray_resnet18.pth)
- notebooks/ → Optional Jupyter notebooks for experiments

Features:

- Fine-tuned ResNet-18 for binary classification
- Handles Normal vs Pneumonia X-rays
- Uses transfer learning for faster training and better accuracy
- Ready-to-use scripts for training and prediction

Example Output & Grad-CAM Visualization:

1. Predicting a single X-ray image:
   Command:
       python predict.py --image_path sample_xray.jpg
   Example Output:
       Prediction: PNEUMONIA (Confidence: 0.94)

2. Grad-CAM visualization highlights areas of the lungs that the model focused on for its prediction.
   Example:
       [Region around infected lungs appears highlighted in heatmap overlay on X-ray]

Disclaimer:

This project is for educational purposes only.
It should not be used for real clinical diagnosis without proper medical validation and regulatory approval.
