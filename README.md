:::writing{variant="document" id="58321"}
# Rice Grain Variety and Quality Classification Using CNN

## 1. Project Overview

Rice is one of the major food crops consumed worldwide. Identifying rice varieties and evaluating grain quality are important for agriculture, food processing, and quality control.

This project develops an image-based rice grain classification system using Convolutional Neural Networks (CNN). The system analyzes an uploaded rice grain image and predicts its variety and quality category.

The project includes a web-based interface that allows users to upload an image and view the predicted results along with the model confidence.

## 2. Objectives

- Identify rice varieties using grain images.
- Classify rice grain quality into different categories.
- Develop an automated image classification system using CNN.
- Provide an easy-to-use website for image upload and prediction.
- Evaluate model performance using accuracy, precision, recall, F1-score, and confusion matrices.

## 3. Rice Classification Categories

### Rice Variety Classification

The variety model classifies rice into five categories:

- Arborio
- Basmati
- Ipsala
- Jasmine
- Karacadag

### Rice Quality Classification

The quality model classifies rice grains into four categories:

- Whole (entero)
- Stained (mancha)
- Broken (quebrado)
- Chalky (tiza)

## 4. Dataset Description

The project uses image datasets for rice variety and rice quality classification.

### Variety Dataset
- Total images: 75,000
- Number of classes: 5
- Images per class: 15,000

### Quality Dataset
- Total images: 6,599
- Number of classes: 4

The datasets were divided into training, validation, and testing sets using a 70:15:15 split.

## 5. Methodology

The project follows these steps:

1. Collect rice grain image datasets.
2. Explore and organize the datasets.
3. Split the images into training, validation, and testing sets.
4. Resize images to 128 × 128 pixels.
5. Normalize pixel values between 0 and 1.
6. Train CNN models for variety and quality classification.
7. Evaluate the trained models using test images.
8. Integrate the models into a Streamlit web application.

## 6. Model Architecture

The CNN model consists of:

- Convolutional layers for feature extraction
- Max pooling layers for dimensionality reduction
- Flatten layer to convert feature maps into a vector
- Dense layer with 128 neurons
- Dropout layer to reduce overfitting
- Softmax output layer for classification

Two separate CNN models were trained: one for rice variety classification and another for rice quality classification.

## 7. Model Performance

The models were evaluated using the test dataset.

| Model | Test Accuracy |
|---|---:|
| Rice Variety Classification | 99.65% |
| Rice Quality Classification | 79.48% |

Performance was also analyzed using precision, recall, F1-score, and confusion matrices.

## 8. Project Features

- Upload rice grain images through a web interface.
- Predict the rice variety.
- Predict the rice quality category.
- Display prediction confidence.
- View model training accuracy and loss graphs.
- Evaluate classification performance using confusion matrices.

## 9. Technologies Used

- Python
- TensorFlow and Keras
- CNN (Convolutional Neural Network)
- Streamlit
- NumPy
- Matplotlib
- Scikit-learn
- VS Code

## 10. Project Structure

```text
Rice_Grain_ML_Project/
│
├── app.py
├── src/
│   ├── prepare_dataset.py
│   ├── dataset_exploration.py
│   ├── load_datasets.py
│   ├── predict_rice.py
│   └── evaluate_models.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── rice_variety_best.keras
│   └── rice_quality_best.keras
│
├── outputs/
│   ├── plots/
│   └── reports/
│
├── README.md
└── requirements.txt
```

## 11. Installation and Execution

### Step 1: Install dependencies

```bash
py -m pip install tensorflow streamlit numpy pillow scikit-learn matplotlib pandas
```

### Step 2: Run the web application

```bash
py -m streamlit run app.py
```

### Step 3: Open the website

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Upload a rice grain image to view the predicted variety and quality.

## 12. Limitations

- Quality classification accuracy is lower than variety classification accuracy.
- Some quality categories may be confused with each other due to visual similarities.
- Predictions may be affected by image lighting, background, and image quality.
- The model is trained on specific dataset categories and may not recognize varieties outside them.
- Prediction confidence does not guarantee the actual commercial grade of rice.

## 13. Future Enhancements

- Improve quality classification accuracy.
- Add more rice varieties and quality categories.
- Use a larger and more diverse dataset.
- Improve image preprocessing and data augmentation.
- Develop a mobile-friendly application.
- Explore real-time rice grain analysis using a camera.

## 14. Conclusion

This project demonstrates an automated rice grain classification system using CNN and image processing. It combines rice variety identification and quality classification in a single web application. The variety model achieved 99.65% test accuracy, while the quality model achieved 79.48% test accuracy. The system provides a useful foundation for further development of automated rice inspection and quality assessment.
:::