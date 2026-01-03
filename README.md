Stock Market AI – Cross-Sectional Ranking Model

This project implements a cross-sectional machine learning system for ranking stocks using engineered factor-based features and a Gradient Boosting classifier.

The system includes:

Feature engineering pipeline

Model training

REST API deployment using FastAPI

Dockerized inference service

Architecture Overview

Feature engineering generates cross-sectional ranking features

A Gradient Boosting classifier is trained to predict outperformers

The trained model is exposed via a FastAPI REST API

The entire inference stack is containerized using Docker

Tech Stack

Python 3.11

NumPy, Pandas

scikit-learn

FastAPI + Uvicorn

Docker

Model Training

Train the model locally:

python src/models/train_cross_sectional_model.py


This generates:

models/cross_sectional_gbm.joblib

API Deployment (Local)

Run the API locally:

uvicorn deploy_api:app --reload


API available at:

http://localhost:8000

Docker Deployment

Build the Docker image:

docker build -t stock-market-ai .


Run the container:

docker run -p 8000:8000 stock-market-ai

Notes on Reproducibility

The current setup assumes that model training and inference are executed in compatible Python and library environments.

A fully reproducible setup (training inside Docker) is planned as a future improvement.

Disclaimer

This project is for research and educational purposes only and is not financial advice.