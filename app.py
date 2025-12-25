"""
Brain Tumor Detection Web Application
Streamlit-based demo application
"""
import streamlit as st
import numpy as np
from PIL import Image
import os
from utils import preprocess_image, predict_tumor, load_model, create_dummy_model, CLASS_NAMES
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        padding-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .tumor-detected {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
    }
    .no-tumor {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_tumor_model():
    """Load the trained model (cached for performance)."""
    model_path = 'models/brain_tumor_model.h5'
    if os.path.exists(model_path):
        return load_model(model_path)
    else:
        st.warning("⚠️ Pre-trained model not found. Using demo mode.")
        return create_dummy_model()

def main():
    # Header
    st.markdown('<h1 class="main-header">🧠 Brain Tumor Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered MRI Image Analysis for Early Detection</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("📋 About")
        st.info("""
        This application uses a Convolutional Neural Network (CNN) 
        to detect brain tumors in MRI images.
        
        **Supported Classes:**
        - Glioma
        - Meningioma  
        - No Tumor
        - Pituitary Tumor
        """)
        
        st.header("📤 Instructions")
        st.write("""
        1. Upload a brain MRI image
        2. Click 'Detect Tumor'
        3. View prediction results
        """)
        
        st.header("ℹ️ Model Info")
        model = load_tumor_model()
        if model is not None:
            st.success("✅ Model loaded successfully")
        else:
            st.error("❌ Model not available")
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📷 Upload MRI Image")
        uploaded_file = st.file_uploader(
            "Choose an MRI image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a brain MRI scan image"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded MRI Image", use_container_width=True)
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
    
    with col2:
        st.header("🔍 Detection Results")
        
        if uploaded_file is not None:
            if st.button("🔬 Detect Tumor", type="primary", use_container_width=True):
                with st.spinner("Analyzing image..."):
                    # Preprocess image
                    processed_image = preprocess_image(image)
                    
                    # Get prediction
                    model = load_tumor_model()
                    if model is not None:
                        results = predict_tumor(model, processed_image)
                        
                        # Display results
                        st.markdown("---")
                        
                        # Main prediction
                        if results['has_tumor']:
                            st.markdown(
                                f"""
                                <div class="prediction-box tumor-detected">
                                    <h2>⚠️ Tumor Detected</h2>
                                    <h3>Type: {results['predicted_class']}</h3>
                                    <h4>Confidence: {results['confidence']*100:.2f}%</h4>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                f"""
                                <div class="prediction-box no-tumor">
                                    <h2>✅ No Tumor Detected</h2>
                                    <h3>Result: Healthy Brain</h3>
                                    <h4>Confidence: {results['confidence']*100:.2f}%</h4>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        
                        # Confidence scores chart
                        st.subheader("📊 Confidence Scores")
                        fig, ax = plt.subplots(figsize=(8, 5))
                        classes = list(results['all_scores'].keys())
                        scores = [results['all_scores'][c] * 100 for c in classes]
                        colors = ['#f44336' if c == results['predicted_class'] else '#90caf9' for c in classes]
                        
                        bars = ax.barh(classes, scores, color=colors)
                        ax.set_xlabel('Confidence (%)')
                        ax.set_title('Prediction Confidence by Class')
                        ax.set_xlim(0, 100)
                        
                        # Add value labels on bars
                        for i, (bar, score) in enumerate(zip(bars, scores)):
                            ax.text(score + 1, i, f'{score:.1f}%', 
                                   va='center', fontweight='bold')
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        
                        # Detailed scores
                        with st.expander("📈 Detailed Confidence Scores"):
                            for class_name, score in results['all_scores'].items():
                                st.progress(score, text=f"{class_name}: {score*100:.2f}%")
                    else:
                        st.error("Model not available. Please train the model first.")
        else:
            st.info("👆 Please upload an MRI image to get started")
            st.markdown("---")
            st.markdown("### 💡 Sample Usage")
            st.write("""
            This application can analyze brain MRI images and detect:
            - **Glioma tumors**
            - **Meningioma tumors**
            - **Pituitary tumors**
            - **No tumor** (healthy brain)
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>Built with ❤️ using TensorFlow, Keras, and Streamlit</p>
        <p>For demonstration purposes only - Not for medical diagnosis</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

