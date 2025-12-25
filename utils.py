"""
Utility functions for image preprocessing and prediction
"""
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

# Class names for tumor detection
CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary Tumor']

def preprocess_image(image, target_size=(150, 150)):
    """
    Preprocess image for model prediction.
    
    Args:
        image: PIL Image or numpy array
        target_size: Target size for resizing (height, width)
    
    Returns:
        Preprocessed image array ready for model input
    """
    # Convert PIL to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    
    # Resize image
    image = cv2.resize(image, target_size)
    
    # Normalize pixel values to [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Add channel dimension
    image = np.expand_dims(image, axis=-1)
    
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    
    return image

def predict_tumor(model, image):
    """
    Predict tumor type from MRI image.
    
    Args:
        model: Trained Keras model
        image: Preprocessed image array
    
    Returns:
        Dictionary with predictions and confidence scores
    """
    # Make prediction
    predictions = model.predict(image, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class_idx])
    
    # Get class name
    predicted_class = CLASS_NAMES[predicted_class_idx]
    
    # Get all confidence scores
    confidence_scores = {
        CLASS_NAMES[i]: float(predictions[0][i])
        for i in range(len(CLASS_NAMES))
    }
    
    return {
        'predicted_class': predicted_class,
        'confidence': confidence,
        'all_scores': confidence_scores,
        'has_tumor': predicted_class != 'No Tumor'
    }

def load_model(model_path='models/brain_tumor_model.h5'):
    """
    Load trained model from file.
    
    Args:
        model_path: Path to saved model file
    
    Returns:
        Loaded Keras model
    """
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please train the model first using train_model.py")
        return None

def create_dummy_model():
    """
    Create a dummy model for demonstration purposes.
    This is used when no trained model is available.
    
    Returns:
        Untrained model (for demo only)
    """
    from model import create_model
    return create_model()




