"""Task 03: Classify cat and dog images using HOG features and a linear SVM."""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# Change this path if the dataset is stored somewhere else.
DATA_DIR = r"D:\kagglecatsanddogs_5340\PetImages"

IMAGE_SIZE = (128, 128)
MAX_IMAGES_PER_CLASS = 3000
TEST_SIZE = 0.20
RANDOM_STATE = 42

CLASSES = {
    "Cat": 0,
    "Dog": 1,
}


def extract_hog_features(image):
    """Resize an image and convert it into a HOG feature vector."""
    image = cv2.resize(image, IMAGE_SIZE)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return hog(
        gray_image,
        orientations=12,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
    )


def load_dataset():
    """Load a balanced subset of cat and dog images."""
    features = []
    labels = []

    print("Loading images and extracting HOG features...")

    for class_name, label in CLASSES.items():
        folder_path = os.path.join(DATA_DIR, class_name)

        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"{class_name} folder not found: {folder_path}")

        processed = 0
        skipped = 0

        for image_name in os.listdir(folder_path):
            if processed >= MAX_IMAGES_PER_CLASS:
                break

            if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            image_path = os.path.join(folder_path, image_name)

            try:
                image = cv2.imread(image_path)

                if image is None:
                    skipped += 1
                    continue

                features.append(extract_hog_features(image))
                labels.append(label)
                processed += 1
            except (cv2.error, ValueError):
                skipped += 1

        print(f"{class_name} images processed: {processed}")
        print(f"{class_name} images skipped: {skipped}")

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
    )


def plot_confusion_matrix(matrix):
    """Display and save the confusion matrix."""
    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, cmap="viridis")
    plt.title("Confusion Matrix - SVM Cats vs Dogs")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks([0, 1], ["Cat", "Dog"])
    plt.yticks([0, 1], ["Cat", "Dog"])

    threshold = matrix.max() / 2
    for row in range(2):
        for column in range(2):
            text_color = "white" if matrix[row, column] < threshold else "black"
            plt.text(
                column,
                row,
                matrix[row, column],
                ha="center",
                va="center",
                color=text_color,
            )

    plt.colorbar()
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.show()


def main():
    features, labels = load_dataset()

    print("\nFeature shape:", features.shape)
    print("Labels shape:", labels.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    print("\nTraining samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nTraining SVM model...")

    svm_model = LinearSVC(
        C=0.01,
        random_state=RANDOM_STATE,
        max_iter=100000,
        tol=1e-3,
        dual="auto",
    )
    svm_model.fit(X_train_scaled, y_train)

    print("SVM training completed.")

    predictions = svm_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    print("\nModel Evaluation")
    print("================")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Cat", "Dog"],
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    plot_confusion_matrix(matrix)
    print("\nConfusion matrix saved as confusion_matrix.png")


if __name__ == "__main__":
    main()
