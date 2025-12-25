"""
Training script for Brain Tumor Detection Model
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import create_model
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def create_data_generators(data_dir, batch_size=32, img_size=(150, 150)):
    """
    Create data generators for training and validation.
    
    Args:
        data_dir: Directory containing dataset with subdirectories for each class
        batch_size: Batch size for training
        img_size: Target image size
    
    Returns:
        train_generator, validation_generator
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2  # 80% train, 20% validation
    )
    
    # Only rescaling for validation
    validation_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        color_mode='grayscale'
    )
    
    # Validation generator
    validation_generator = validation_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        color_mode='grayscale'
    )
    
    return train_generator, validation_generator

def train_model(data_dir='data', epochs=50, batch_size=32):
    """
    Train the brain tumor detection model.
    
    Args:
        data_dir: Directory containing dataset
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    print("=" * 50)
    print("Brain Tumor Detection Model Training")
    print("=" * 50)
    
    # Check if data directory exists
    if not os.path.exists(data_dir):
        print(f"\n⚠️  Data directory '{data_dir}' not found!")
        print("\nPlease organize your dataset in the following structure:")
        print("data/")
        print("  ├── glioma/")
        print("  ├── meningioma/")
        print("  ├── no_tumor/")
        print("  └── pituitary/")
        print("\nYou can download the dataset from:")
        print("https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset")
        return
    
    # Create data generators
    print("\n📊 Loading and preprocessing data...")
    train_gen, val_gen = create_data_generators(data_dir, batch_size)
    
    print(f"\n✅ Found {train_gen.samples} training samples")
    print(f"✅ Found {val_gen.samples} validation samples")
    print(f"✅ Classes: {list(train_gen.class_indices.keys())}")
    
    # Create model
    print("\n🧠 Creating model architecture...")
    model = create_model(input_shape=(150, 150, 1), num_classes=4)
    model.summary()
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'models/brain_tumor_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
    ]
    
    # Train model
    print("\n🚀 Starting training...")
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save('models/brain_tumor_model.h5')
    print("\n✅ Model saved to models/brain_tumor_model.h5")
    
    # Plot training history
    plot_training_history(history)
    
    print("\n" + "=" * 50)
    print("Training completed!")
    print("=" * 50)

def plot_training_history(history):
    """Plot training and validation accuracy/loss."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('models/training_history.png')
    print("\n📊 Training history saved to models/training_history.png")

if __name__ == "__main__":
    # You can modify these parameters
    DATA_DIR = 'data'  # Change to your dataset directory
    EPOCHS = 50
    BATCH_SIZE = 32
    
    train_model(data_dir=DATA_DIR, epochs=EPOCHS, batch_size=BATCH_SIZE)




