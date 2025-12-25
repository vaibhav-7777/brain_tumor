# 🚀 How to Run the Brain Tumor Detection Project

## Quick Start (3 Steps)

### Step 1: Install Dependencies

Open PowerShell or Command Prompt in the project folder and run:

```bash
pip install -r requirements.txt
```

**Note:** If you get permission errors, use:
```bash
pip install --user -r requirements.txt
```

### Step 2: Run the Application

```bash
streamlit run app.py
```

### Step 3: Open in Browser

The app will automatically open in your browser at:
```
http://localhost:8501
```

If it doesn't open automatically, copy the URL from the terminal and paste it in your browser.

---

## 🎯 What You'll See

1. **Web Interface** opens in your browser
2. **Upload Button** - Click to upload a brain MRI image
3. **Detect Tumor Button** - Click to analyze the image
4. **Results** - Shows prediction with confidence scores

---

## ⚠️ Important Notes

### Demo Mode
- If you haven't trained a model yet, the app will run in **demo mode**
- Demo mode uses an untrained model (predictions will be random)
- This is fine for testing the interface!

### To Get Real Predictions
You need to train the model first:

1. **Get a dataset** (organize images in folders):
   ```
   data/
   ├── glioma/
   ├── meningioma/
   ├── no_tumor/
   └── pituitary/
   ```

2. **Train the model**:
   ```bash
   python train_model.py
   ```

3. **Run the app again**:
   ```bash
   streamlit run app.py
   ```

---

## 🛠️ Troubleshooting

### Problem: "pip is not recognized"
**Solution:** Install Python first, or use `python -m pip` instead:
```bash
python -m pip install -r requirements.txt
```

### Problem: "streamlit is not recognized"
**Solution:** Make sure pip install completed successfully. Try:
```bash
python -m pip install streamlit
python -m streamlit run app.py
```

### Problem: Port 8501 already in use
**Solution:** Streamlit will automatically use the next available port (8502, 8503, etc.)

### Problem: TensorFlow installation fails
**Solution:** Try installing TensorFlow separately:
```bash
pip install tensorflow==2.15.0
```

### Problem: Out of memory errors
**Solution:** The demo mode uses minimal memory. If training, reduce batch size in `train_model.py`

---

## 📋 Complete Command List

```bash
# 1. Navigate to project folder
cd C:\Users\ACER\OneDrive\Desktop\brain

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Setup directories
python setup.py

# 4. (Optional) Train model (if you have data)
python train_model.py

# 5. Run the application
streamlit run app.py

# 6. Test prediction (optional)
python test_prediction.py
```

---

## 🎬 Demo Flow

1. **Start the app** → `streamlit run app.py`
2. **Upload an image** → Click "Upload an MRI image"
3. **Select a file** → Choose any brain MRI image (JPG/PNG)
4. **Click "Detect Tumor"** → See the prediction results
5. **View results** → Check confidence scores and visualization

---

## 💡 Pro Tips

- **First time?** Just run `streamlit run app.py` - it works in demo mode!
- **For interview?** Have a few sample MRI images ready to upload
- **Want real predictions?** Train the model with a dataset first
- **Stuck?** Check `DEMO_GUIDE.md` for interview tips

---

## ✅ Success Checklist

- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] App runs (`streamlit run app.py`)
- [ ] Browser opens automatically
- [ ] Can upload an image
- [ ] Can see prediction results

You're all set! 🎉




