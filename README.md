# CINN WS2025: Neural Network from Scratch

This project is an implementation of a simple neural network from scratch for the **Computational Intelligence and Neural Networks (CSEN1121)** course at the German University in Cairo (GUC).

The goal is to build, train, and evaluate a neural network using only basic libraries like NumPy. The project covers the full machine learning workflow, from data preprocessing and visualization to model implementation and evaluation.

**Note:** Per project requirements, high-level machine learning frameworks (like TensorFlow, Keras, or PyTorch's `model.Sequential()` or `.fit()` methods) are **strictly prohibited**.

---

## 📊 Dataset

This project uses the **Heart Disease (Cleveland)** dataset from the UCI Machine Learning Repository.

* **Problem:** Binary classification to predict the presence (1) or absence (0) of heart disease.
* **Features:** 13 numerical and categorical attributes (e.g., age, sex, cholesterol).
* **Model Architecture:** The model will implement the required `[13, 10, 1]` architecture (13 input features, 10 hidden neurons, 1 output neuron).

---

## 📁 Project Structure

The repository is organized into subfolders for clarity:
```
CINN-Project/
│
├── data/
│   └── cleveland.data    # The raw dataset file
│
├── plots/
│   └── (Output folder for saved .png visualizations)
│
├── src/
│   ├── __init__.py         # Makes 'src' a Python package
│   ├── preprocessing.py    # Functions for loading and cleaning data
│   └── visualizations.py   # Functions for plotting
│
├── main.py                 # Main script to run the pipeline
├── requirements.txt        # Project dependencies
└── README.md               # This file
```
