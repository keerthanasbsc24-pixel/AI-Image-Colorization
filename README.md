
# AI-Based Image Colorization Using Deep Learning

## Project Overview
This project uses a Deep Learning-based U-Net model to convert grayscale images into colour images.

The model predicts colour information using the LAB colour space and generates a colourized output.

## Technologies Used
- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Streamlit

## Model Architecture
U-Net (Convolutional Neural Network)

## Dataset
The model is trained using paired grayscale and colour images.

- Training images: 5000
- Testing images: 739
- Image resolution: 400 x 400

## Features
- Upload grayscale images.
- Generate colourized images.
- Display original and colourized images.
- Download the colourized result.
- Preserve original image dimensions.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Structure

```text
Image-Colorization/
├── app.py
├── requirements.txt
├── README.md
└── colorization_model.keras
```

## Developed Using
Deep Learning and U-Net Architecture.
