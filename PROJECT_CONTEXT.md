# Smart Plant Care & Disease Detection System

## Goal

Detect plant diseases from leaf images and provide treatment suggestions.

## Pipeline

Leaf Image Upload
→ OpenCV preprocessing
→ MobileNetV2 prediction
→ Plant + disease identification
→ Web scraping for treatments
→ Display results in Streamlit UI

## Tech Stack

Python
TensorFlow
OpenCV
Streamlit
BeautifulSoup
NumPy

## Dataset

PlantVillage dataset

## Model

MobileNetV2 transfer learning
Input size: 224x224
Output: 38 plant disease classes

## Key Modules

src/preprocessing → image processing
src/prediction → model loading + inference
src/web_mining → treatment scraping
ui/app.py → Streamlit interface

## Output

Plant name
Disease name
Confidence score
Treatment suggestions
