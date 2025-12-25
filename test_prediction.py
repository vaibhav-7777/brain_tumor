"""
Test script for brain tumor detection model
"""
import numpy as np
from PIL import Image
from utils import preprocess_image, predict_tumor, load_model, create_dummy_model
import os

def test_with_sample_image():
    """Test the model with a sample image."""
    print("=" * 50)
    print("Brain Tumor Detection - Test Script")
    print("=" * 50)
    
    # Load model
    print("\n📦 Loading model...")
    model_path = 'models/brain_tumor_model.h5'
    
    if os.path.exists(model_path):
        model = load_model(model_path)
        print("✅ Model loaded successfully")
    else:
        print("⚠️  Pre-trained model not found. Using demo model.")
        model = create_dummy_model()
        print("⚠️  Note: Demo model is not trained. Results will be random.")
    
    # Create a dummy test image (grayscale, 150x150)
    print("\n🖼️  Creating test image...")
    test_image = np.random.randint(0, 255, (150, 150), dtype=np.uint8)
    test_image_pil = Image.fromarray(test_image)
    
    # Preprocess
    print("🔄 Preprocessing image...")
    processed_image = preprocess_image(test_image_pil)
    
    # Predict
    print("🔍 Making prediction...")
    results = predict_tumor(model, processed_image)
    
    # Display results
    print("\n" + "=" * 50)
    print("PREDICTION RESULTS")
    print("=" * 50)
    print(f"\nPredicted Class: {results['predicted_class']}")
    print(f"Confidence: {results['confidence']*100:.2f}%")
    print(f"Has Tumor: {results['has_tumor']}")
    
    print("\nAll Confidence Scores:")
    for class_name, score in results['all_scores'].items():
        print(f"  {class_name}: {score*100:.2f}%")
    
    print("\n" + "=" * 50)
    print("Test completed!")
    print("=" * 50)

if __name__ == "__main__":
    test_with_sample_image()




