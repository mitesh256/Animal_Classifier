import cv2
import numpy as np
from skimage.feature import hog
import joblib
import sys



IMAGE_SIZE = (128, 128)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

MODEL_SAVE_PATH = "animal_classifier_model.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"


def load_model():
    try:
        model = joblib.load(MODEL_SAVE_PATH)
        class_names = joblib.load(LABEL_ENCODER_PATH)
        print("Model loaded")
        return model, class_names
    except FileNotFoundError:
        print("Model not found")
        sys.exit(1)


def extract_image_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        print(f"Error reading image {image_path}")
        sys.exit(1)
    resized_image = cv2.resize(image, IMAGE_SIZE)

    grey_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)

    hog_features = hog(
        grey_image,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True
    )
    return hog_features.reshape(1, -1)


def predict_animal(model, class_name, image_path):
    print(f"Analyzing image: {image_path}")

    features = extract_image_features(image_path)
    prediction = model.predict(features)[0]
    predicted_class = class_name[prediction]

    try:
        probabilities = model.predict_proba(features)[0]
        confidence = probabilities[prediction] * 100

        print(f"Predicted Animal: {predicted_class}")
        print(f"Confidence: {confidence}")

        print("Top 3 Predictions:")
        top_3_indices = np.argsort(probabilities)[-3:][::-1]
        for idx in top_3_indices:
            print(f"{idx}: {probabilities[idx] * 100.0:.2f}%")
        print()

    except AttributeError:
        print("No prediction found")

    display_prediction(image_path, predicted_class)

def display_prediction(image_path, predicted_class):
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    font = cv2.FONT_HERSHEY_SIMPLEX
    text = f"Predicted Animal: {predicted_class}"
    cv2.putText(image_rgb, text, (10, 30), font, 1, (255, 255, 255), 2)

    output_path = f"Prediction_result_{predicted_class}.jpg"
    cv2.imwrite(output_path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_image.py <path_to_image>")
        sys.exit(1)
    image = sys.argv[1]
    model, class_names = load_model()
    predict_animal(model, class_names, image)

