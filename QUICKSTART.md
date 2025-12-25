# Quick Start Guide

## 🚀 Running the Demo (Without Training)

If you just want to see the application in action without training a model:

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

3. **Note:** The app will run in demo mode if no trained model is found. For accurate predictions, you'll need to train the model first.

## 🎓 Training Your Own Model

### Step 1: Prepare Dataset

Organize your brain tumor MRI dataset in the following structure:

```
data/
├── glioma/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── meningioma/
│   ├── image1.jpg
│   └── ...
├── no_tumor/
│   ├── image1.jpg
│   └── ...
└── pituitary/
    ├── image1.jpg
    └── ...
```

### Step 2: Train the Model

```bash
python train_model.py
```

The script will:
- Load and preprocess images
- Split data into training/validation sets
- Train the CNN model
- Save the best model to `models/brain_tumor_model.h5`

### Step 3: Run the Application

```bash
streamlit run app.py
```

## 📊 Dataset Sources

You can find brain tumor MRI datasets at:
- Kaggle: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- Other medical imaging repositories

## 🧪 Testing

Run the test script to verify everything works:

```bash
python test_prediction.py
```

## 💡 Tips for Interview Demo

1. **Have sample images ready** - Prepare a few MRI images for live demonstration
2. **Explain the architecture** - Be ready to discuss the CNN layers and design choices
3. **Show the code structure** - Highlight modular design and best practices
4. **Discuss improvements** - Mention potential enhancements (data augmentation, transfer learning, etc.)
5. **Performance metrics** - If you've trained a model, be ready to discuss accuracy, precision, recall

## 🎯 Key Features to Highlight

- **Deep Learning**: CNN architecture for medical image classification
- **Web Application**: User-friendly Streamlit interface
- **Image Processing**: Proper preprocessing pipeline
- **Model Deployment**: Production-ready application structure
- **Code Quality**: Clean, modular, well-documented code




