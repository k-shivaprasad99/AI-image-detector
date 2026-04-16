<<<<<<< HEAD
# ⚡ AI Image Authenticity Detector

This project is an **Advanced Forensic Analysis Tool** developed to classify images as either "Real" or "AI-Generated". It uses a MobileNetV2 backbone via Transfer Learning and provides a beautiful, responsive User Interface powered by Gradio.

**Author:** K. Shiva Prasad (Hall Ticket: 101023861028)
**Guide:** Ms. Kalyani Mam | BCA 3rd Year

## 📦 Prerequisites
- **Python 3.10+**
- A virtual environment (recommended)

## 🛠️ Installation

1. **Set up a Virtual Environment (Optional but Recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate
   ```

2. **Install Dependencies:**
   Ensure you are in the project root directory and run:
   ```powershell
   pip install -r requirements.txt
   ```

## 🚀 Running the Application

To avoid Windows Console encoding errors with the application's rich UI typography and emojis, you must run Python with the `-X utf8` flag. 

1. **Launch the Gradio Interface:**
   ```powershell
   python -X utf8 run_app.py
   ```
   
   *(If you are using the virtual environment, the command is `.\.venv\Scripts\python.exe -X utf8 run_app.py`)*

2. **Access the App:**
   Once the models load successfully, the terminal will provide a local URL. 
   Open your browser and navigate to: **http://127.0.0.1:7869**

## 🏋️ Training the Model (Optional)
If you wish to retrain the underlying MobileNetV2 model on a custom dataset, ensure you have a `Dataset/train` folder separated into `real/` and `ai_generated/` classes.

Run the training pipeline using the CLI flag:
```powershell
python -X utf8 ai_image_detector.py --train
```
This performs a two-phase transfer learning on your dataset, validates the metrics, and saves `ai_detector_model.h5`.

## 🧬 How to Use
1. **Upload an Image**: Drag & drop or click to upload a photo (JPG/PNG).
2. **Analyse**: Click the **ANALYSE IMAGE** button.
3. **View Report**: A detailed forensic card will display the verdict, dual-confidence bars, and the execution inference time.
=======
# AI-image-detector
>>>>>>> 6e701539d2e5999eec51680b8a97104482297742
