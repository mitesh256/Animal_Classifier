import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


# STEP 1: Configuration

# Define paths and parameters
DATASET_PATH = "dataset/"  # Folder containing animal subfolders
IMAGE_SIZE = (128, 128)  # Resize all images to this size (smaller = faster)
MODEL_SAVE_PATH = "animal_classifier_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"

# HOG feature parameters
HOG_ORIENTATIONS = 9  # Number of gradient directions to consider
HOG_PIXELS_PER_CELL = (8, 8)  # Size of each cell for gradient calculation
HOG_CELLS_PER_BLOCK = (2, 2)  # Cells grouped for normalization

print("=" * 60)
print("🐾 Animal Image Classification Training")
print("=" * 60)



# STEP 2: Load Images from Folder Structure

def load_dataset(dataset_path):

    images = []
    labels = []
    class_names = []

    # Get all subfolder names (these are our animal classes)
    for class_name in sorted(os.listdir(dataset_path)):
        class_path = os.path.join(dataset_path, class_name)

        # Skip if not a directory
        if not os.path.isdir(class_path):
            continue

        class_names.append(class_name)
        print(f"Loading images from: {class_name}...")

        # Load all images from this class folder
        image_count = 0
        for image_name in os.listdir(class_path):
            image_path = os.path.join(class_path, image_name)

            # Read image using OpenCV
            image = cv2.imread(image_path)

            if image is not None:
                images.append(image)
                labels.append(class_name)  # Store class name as label
                image_count += 1

        print(f"  ✓ Loaded {image_count} images from {class_name}")

    print(f"\n✓ Total images loaded: {len(images)}")
    print(f"✓ Total classes: {len(class_names)}")
    print(f"✓ Classes: {class_names}\n")

    return images, labels, class_names



# STEP 3: Extract HOG Features from Images

def extract_features(images):

    features = []

    print("Extracting HOG features from images...")
    for idx, image in enumerate(images):
        # Resize image to fixed size (consistency is important)
        resized_image = cv2.resize(image, IMAGE_SIZE)

        # Convert to grayscale (HOG works on intensity, not color)
        gray_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)

        # Extract HOG features
        # HOG detects edges and shapes by analyzing gradient orientations
        hog_features = hog(
            gray_image,
            orientations=HOG_ORIENTATIONS,
            pixels_per_cell=HOG_PIXELS_PER_CELL,
            cells_per_block=HOG_CELLS_PER_BLOCK,
            block_norm='L2-Hys',  # Normalization method
            visualize=False,  # Set True to see HOG visualization
            feature_vector=True  # Return as 1D array
        )

        features.append(hog_features)

        # Progress indicator
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(images)} images...")

    features = np.array(features)
    print(f"✓ Feature extraction complete!")
    print(f"✓ Feature vector size: {features.shape[1]} dimensions\n")

    return features



# STEP 4: Encode Text Labels to Numbers

def encode_labels(labels, class_names):

    # Create a mapping: class_name -> number
    label_to_num = {name: idx for idx, name in enumerate(class_names)}

    # Convert each label to its corresponding number
    encoded_labels = np.array([label_to_num[label] for label in labels])

    return encoded_labels


# STEP 5: Train Machine Learning Classifier

def train_classifier(X_train, y_train, classifier_type='svm'):

    print(f"Training {classifier_type.upper()} classifier...")

    if classifier_type == 'svm':
        # SVM (Support Vector Machine) - finds best boundary between classes

        model = SVC(
            kernel='rbf',  # Radial Basis Function kernel (handles non-linear data)
            C=10,  # Regularization (higher = less errors on training)
            gamma='scale',  # Kernel coefficient (auto-adjusted)
            probability=True,  # Enable probability estimates
            random_state=42
        )
    else:
        # Random Forest - ensemble of decision trees

        model = RandomForestClassifier(
            n_estimators=200,  # Number of trees in forest
            max_depth=30,  # Maximum depth of each tree
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )

    # Train the model
    model.fit(X_train, y_train)

    print(f"✓ {classifier_type.upper()} training complete!\n")
    return model



# STEP 6: Evaluate Model Performance

def evaluate_model(model, X_test, y_test, class_names):

    print("Evaluating model performance...")

    # Make predictions on test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n{'=' * 60}")
    print(f"🎯 Model Accuracy: {accuracy * 100:.2f}%")
    print(f"{'=' * 60}\n")

    # Detailed classification report
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    # Visualize confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Animal Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    print("✓ Confusion matrix saved as 'confusion_matrix.png'\n")
    plt.close()


if __name__ == "__main__":
    # Step 1: Load dataset
    images, labels, class_names = load_dataset(DATASET_PATH)

    # Step 2: Extract HOG features
    features = extract_features(images)

    # Step 3: Encode labels to numbers
    encoded_labels = encode_labels(labels, class_names)

    # Step 4: Split into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        features, encoded_labels,
        test_size=0.2,  # 20% for testing
        random_state=42,  # For reproducible results
        stratify=encoded_labels  # Maintain class distribution
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}\n")

    # Step 5: Train classifier (choose 'svm' or 'random_forest')
    model = train_classifier(X_train, y_train, classifier_type='svm')

    # Step 6: Evaluate model
    evaluate_model(model, X_test, y_test, class_names)

    # Step 7: Save trained model and class names
    joblib.dump(model, MODEL_SAVE_PATH)
    joblib.dump(class_names, LABEL_ENCODER_PATH)

    print(f"✓ Model saved as '{MODEL_SAVE_PATH}'")
    print(f"✓ Class names saved as '{LABEL_ENCODER_PATH}'")
    print("\n🎉 Training Complete! You can now use 'predict_image.py' to classify new images.\n")
