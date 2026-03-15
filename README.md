# Smart Plant Care & Disease Detection System

A computer vision and web mining application for plant disease detection and treatment suggestions. It uses OpenCV for image preprocessing, TensorFlow MobileNetV2 for plant/disease prediction, BeautifulSoup and requests for scraping treatment advice, and NLTK + scikit-learn for text preprocessing and classification. The interface is built with Streamlit.

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Place your plant/disease image data in the `dataset/` folder (see `dataset/README.md` for layout).

3. Train the CNN (optional if you already have a saved model):

   ```bash
   python -m src.training.train_cnn
   ```

4. Run the Streamlit UI:

   ```bash
   streamlit run ui/app.py
   ```

   Or use the convenience entry point:

   ```bash
   python main.py
   ```

## Project structure

- `dataset/` – Raw/processed plant images and labels
- `models/` – Saved TensorFlow and sklearn models
- `src/` – Core packages: preprocessing, prediction, web_mining, text_processing, training, data
- `ui/` – Streamlit web interface
