"""
Setup script for Brain Tumor Detection Project
"""
import os

def create_directories():
    """Create necessary directories for the project."""
    directories = [
        'models',
        'data',
        'data/glioma',
        'data/meningioma',
        'data/no_tumor',
        'data/pituitary'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def create_readme_files():
    """Create README files in data directories."""
    readme_content = """# Dataset Directory

Place your MRI images in this directory.

Supported formats: JPG, JPEG, PNG

For training, organize images as:
- glioma/ - Glioma tumor images
- meningioma/ - Meningioma tumor images  
- no_tumor/ - Healthy brain images
- pituitary/ - Pituitary tumor images
"""
    
    readme_path = 'data/README.md'
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    print(f"✅ Created: {readme_path}")

if __name__ == "__main__":
    print("=" * 50)
    print("Setting up Brain Tumor Detection Project")
    print("=" * 50)
    print("\n📁 Creating directories...")
    create_directories()
    print("\n📝 Creating README files...")
    create_readme_files()
    print("\n" + "=" * 50)
    print("Setup completed!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Add your dataset to the 'data' directory")
    print("3. Train the model: python train_model.py")
    print("4. Run the app: streamlit run app.py")




