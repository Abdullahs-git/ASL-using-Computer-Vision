import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
from skimage.feature import hog
from skimage import io, color, transform

dataset_path = r"C:\Users\Panda\Desktop\ASL\dataset\asl_alphabet_train\asl_alphabet_train"
IMG_SIZE = (64, 64)
MAX_PER_CLASS = 1000  

def load_data(root_path, img_size=(64, 64), max_per_class=None):
    X, y = [], []
    class_names = sorted(os.listdir(root_path))
    for cls in class_names:
        cls_folder = os.path.join(root_path, cls)
        if not os.path.isdir(cls_folder):
            continue
        count = 0
        for fname in os.listdir(cls_folder):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                img_path = os.path.join(cls_folder, fname)
                try:
                    img = io.imread(img_path)
                    img_gray = color.rgb2gray(img)
                    img_resized = transform.resize(img_gray, img_size)
                    features, _ = hog(img_resized, orientations=9, pixels_per_cell=(8, 8),
                                      cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True)
                    X.append(features)
                    y.append(cls)
                    count += 1
                except Exception as e:
                    print("Error loading", img_path, e)
                if max_per_class is not None and count >= max_per_class:
                    break
    return np.array(X), np.array(y)

def main():
    print("Loading dataset...")
    X, y = load_data(dataset_path, img_size=IMG_SIZE, max_per_class=MAX_PER_CLASS)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    print("Training SVM...")
    model = LinearSVC(max_iter=5000)
    model.fit(X_train, y_train)

    print("Evaluating...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", acc)
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

    joblib.dump(model, "asl_svm_model.pkl")
    joblib.dump(le, "asl_label_encoder.pkl")
    print("Model and label encoder saved!")

if __name__ == "__main__":
    main()
