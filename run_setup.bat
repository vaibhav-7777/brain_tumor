@echo off
echo ========================================
echo Brain Tumor Detection - Setup
echo ========================================
echo.
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Creating directories...
python setup.py
echo.
echo Setup complete!
echo.
echo Next steps:
echo 1. Add your dataset to the 'data' directory (optional)
echo 2. Train the model: python train_model.py (optional)
echo 3. Run the app: streamlit run app.py
echo.
pause




