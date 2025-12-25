# Brain Tumor Detection System

A deep learning-based web application for detecting brain tumors in MRI images using Convolutional Neural Networks (CNN).

## 🎯 Features

- **Real-time Detection**: Upload MRI images and get instant predictions
- **High Accuracy**: CNN model trained on brain tumor MRI dataset
- **User-Friendly Interface**: Clean and intuitive Streamlit web interface
- **Visualization**: Display predictions with confidence scores
- **Multiple Classes**: Detects No Tumor, Glioma, Meningioma, and Pituitary Tumor

## 🚀 Quick Start

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd brain
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Application

1. **Train the model** (optional - pre-trained model included):
```bash
python train_model.py
```

2. **Run the web application**:
```bash
streamlit run app.py
```

3. Open your browser and navigate to `http://localhost:8501`

## 📁 Project Structure

```
brain/
├── app.py                 # Streamlit web application
├── model.py              # CNN model architecture
├── train_model.py        # Training script
├── utils.py              # Utility functions
├── requirements.txt      # Python dependencies
├── README.md            # Project documentation
└── models/              # Saved model directory (created after training)
```

## 🧠 Model Architecture

The model uses a Convolutional Neural Network (CNN) with:
- Multiple convolutional layers with ReLU activation
- MaxPooling layers for dimensionality reduction
- Dropout layers for regularization
- Dense layers for classification
- Softmax output for multi-class prediction

## 📊 Dataset

The model is trained on a brain tumor MRI dataset with 4 classes:
- **No Tumor**: Healthy brain scans
- **Glioma**: Type of brain tumor
- **Meningioma**: Type of brain tumor
- **Pituitary Tumor**: Type of brain tumor

## 🎨 Usage

1. Click "Upload an MRI image" button
2. Select a brain MRI image (JPG, PNG, or JPEG format)
3. Click "Detect Tumor" to analyze the image
4. View the prediction results with confidence scores

## 🔧 Technical Details

- **Framework**: TensorFlow/Keras
- **Frontend**: Streamlit
- **Image Processing**: OpenCV, PIL
- **Model Type**: CNN (Convolutional Neural Network)

## 📝 Notes

- For best results, use MRI images with clear brain structures
- The model works best with images similar to the training data
- Processing time depends on image size and system resources

## 👨‍💻 Interview Highlights

- **Deep Learning**: CNN architecture for image classification
- **Web Development**: Streamlit for rapid prototyping
- **Image Processing**: Preprocessing and augmentation techniques
- **Model Deployment**: Production-ready web application
- **Code Quality**: Clean, modular, and well-documented code

## 📄 License

This project is created for demonstration purposes.




