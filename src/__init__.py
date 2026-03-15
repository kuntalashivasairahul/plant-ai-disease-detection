"""
Smart Plant Care & Disease Detection System – core package.

Subpackages:
- preprocessing: Image preprocessing (OpenCV) for model input and augmentation.
- prediction: Plant/disease prediction via TensorFlow MobileNetV2.
- web_mining: Scraping treatment suggestions (BeautifulSoup + requests).
- text_processing: NLTK + scikit-learn text preprocessing and classification.
- training: Model training utilities for CNN and text classifier.
- data: Dataset loader for plant/disease images.
"""

# Optional: expose main subpackages for convenience
# from src import preprocessing, prediction, web_mining, text_processing, training, data
