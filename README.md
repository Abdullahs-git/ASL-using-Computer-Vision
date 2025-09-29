# 👐 American Sign Language (ASL) Detection using Computer Vision

This project is a **Machine Learning-based ASL Alphabet Detector** built with Python.  
It uses **Histogram of Oriented Gradients (HOG)** for feature extraction and an **SVM classifier** to recognize ASL hand signs.  
For real-time prediction, **OpenCV** and **MediaPipe** are used to capture and track hand gestures from a webcam.  

---

## 📊 Dataset
We used the **[ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)** from Kaggle.  
It contains:
- **87,000+ images** of hands showing ASL letters (A–Z and some special signs).  
- Each image is **200x200 pixels** in RGB format.  
- Data is organized into folders by class (one folder per letter).  

Since the dataset is too large, it is **not included in this repository**.  
👉 To use the dataset:
1. Download it from Kaggle: [ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)  
2. Extract it inside the project folder like this:

# ASL Letter Recognition

## Training the Model
Run the training script to extract features and train the classifier:

```bash
python ASL-ml.py
```

This will:
- Load the dataset
- Extract HOG features
- Train an SVM model
- Save the trained model as `asl_svm_model.pkl` and label encoder as `asl_label_encoder.pkl`

## 🎥 Real-Time Prediction
To use your webcam for real-time ASL detection:

```bash
python Realtime_pred.py
```


- Your hand will be tracked with MediaPipe
- The trained model will predict the ASL letter

## 📦 Requirements
- Python 3.8+
- numpy
- scikit-learn
- scikit-image
- opencv-python
- mediapipe
- joblib

(Install all dependencies with:  
)

## ✨ Future Improvements
- Replace SVM with a Convolutional Neural Network (CNN) for higher accuracy
- Add word-level recognition (not just letters)
- Deploy as a web app or mobile app

---

👨‍💻 Author: Abdullah  
⭐ If you found this useful, give the repo a star!
"# ASL-using-Computer-Vision" 
