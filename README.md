# 🏡 HOUSE PRICE DETECTION

This project predicts house prices using **XGBoost** and provides an **interactive Streamlit dashboard** for exploration and prediction. 

## Features
- Data exploration with plots and correlation heatmaps.
- Interactive house detail analysis.
- Real-time price prediction with an easy-to-use form.
- Fully preprocessed data pipeline saved as a `.pkl` file.
- Streamlit dashboard with images and videos.

## Description
This project predicts Ames house prices using a complete machine learning pipeline including data preprocessing, XGBoost model training, and an interactive Streamlit dashboard. The project contains:

- `data/` : `train.csv` and `test.csv`
- `images/` : Screenshots of dashboard exploration, house details, and prediction
- `models/` : Trained model `house_price_model.pkl`, `house_price_model.py`, Jupyter notebook `House_Price.ipynb`
- `styles/` : CSS files for Streamlit dashboard
- `video/` : Dashboard demonstration video `House_Price_dashboard.mp4`

## Usage
1. Install dependencies:
```bash
pip install -r requirements.txt
```
## Run the Streamlit app
streamlit run app.py


---

## Dashboard Screenshots

### Exploration
![Exploration 1](images/Exploration_1.png)
![Exploration 2](images/Exploration_2.png)

### House Detail
![House Detail 1](images/house_detail_1.png)

### Prediction
![Prediction 1](images/prediction_1.png)
---

[![Watch Demo](images/prediction_1.png)](video/House_Price_dashboard.mp4)

