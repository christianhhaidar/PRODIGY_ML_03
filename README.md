# Cats vs Dogs Classification Using SVM

This project was completed as Task 03 of my Machine Learning Internship at
Prodigy InfoTech. It uses a Support Vector Machine to classify images as cats
or dogs.

## Project Objective

Build an image classifier that distinguishes cats from dogs using a traditional
machine learning pipeline:

1. Load and resize the images.
2. Convert each image to grayscale.
3. Extract Histogram of Oriented Gradients (HOG) features.
4. Standardize the feature values.
5. Train a Linear Support Vector Classifier.
6. Evaluate the model using accuracy, precision, recall, F1-score, and a
   confusion matrix.

## Dataset

The project uses the Microsoft-hosted Kaggle Cats and Dogs dataset. The dataset
is not included in this repository because of its size.

Expected local folder structure:

```text
PetImages/
|-- Cat/
|   |-- 0.jpg
|   `-- ...
`-- Dog/
    |-- 0.jpg
    `-- ...
```

Update `DATA_DIR` in `task3_svm_cats_dogs.py` if your dataset is stored in a
different location.

## Final Configuration

- 3,000 cat images and 3,000 dog images
- Image size: 128 x 128 pixels
- Grayscale image conversion
- HOG orientations: 12
- HOG pixels per cell: 8 x 8
- HOG cells per block: 2 x 2
- Square-root intensity normalization enabled
- 80% training and 20% testing split
- StandardScaler feature scaling
- LinearSVC classifier
- No image augmentation in the final model

## Results

The final model achieved **65.83% test accuracy**.

| Metric | Cat | Dog |
|---|---:|---:|
| Precision | 0.66 | 0.66 |
| Recall | 0.65 | 0.67 |
| F1-score | 0.65 | 0.66 |

Confusion matrix:

```text
[[389 211]
 [199 401]]
```

- 389 cat images were correctly classified as cats.
- 401 dog images were correctly classified as dogs.
- 211 cat images were incorrectly classified as dogs.
- 199 dog images were incorrectly classified as cats.

The initial model achieved 63% accuracy. Increasing the image resolution and
improving the HOG settings raised the accuracy to 65.83%. Experiments with more
images and horizontal-flip augmentation did not provide further improvement.

## Result Screenshots

### Model Output

![Model evaluation output](results/model_output.jpg)

### Confusion Matrix

![Confusion matrix](results/confusion_matrix_result.jpg)

## Installation

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

Run the Python file from the project directory:

```bash
python task3_svm_cats_dogs.py
```

The program prints the evaluation results and saves a new
`confusion_matrix.png` file.

## Repository Structure

```text
Task-03-SVM-Cats-vs-Dogs/
|-- results/
|   |-- confusion_matrix_result.jpg
|   |-- model_output.jpg
|   `-- metrics.txt
|-- .gitignore
|-- README.md
|-- requirements.txt
`-- task3_svm_cats_dogs.py
```

## Key Learning

This task demonstrated how images can be converted into numerical features for
a traditional machine learning model. HOG captures edge and shape information,
while feature scaling helps the SVM compare the extracted values effectively.
The experiments also showed that adding more data or augmentation does not
always guarantee higher accuracy when the main limitation is the feature
representation and model type.
