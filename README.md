# 7-Eleven Sales Forecasting System

This is a production-grade ML system to predict daily sales for retail stores using weather, promotions, and historical data.

## Prerequisites

You must have the following installed:
```
pip install -r requirements.txt
```

Key libraries: Scikit-learn, XGBoost, TensorFlow, Pandas, FastAPI, SQLAlchemy, MLflow

## Project Structure

This project has the following major parts:

1. **fortest.py** - Contains code for training ML models. Compares 5 algorithms (XGBoost, Random Forest, LSTM, Gradient Boosting, Ridge) and saves the best model using MLflow tracking.

2. **forpred.py** - Contains prediction logic, database operations, weather integration, and automated retraining triggers.

3. **app.py** - Contains FastAPI REST API that receives requests, calls prediction functions, and returns sales forecasts.

4. **Dockerfile** - Configuration file to containerize the application for deployment on AWS EC2.

5. **requirements.txt** - Lists all Python dependencies required for the project.

## Setup

1. Create a .env file in the project directory:
```
DB_HOST=localhost
DB_PORT=3306
DB_NAME=sales_forecast
DB_USER=your_username
DB_PASSWORD=your_password
```

2. Install MySQL and create the database:
```sql
CREATE DATABASE sales_forecast;
```

## Running the Project

1. Ensure you are in the project home directory. Train the ML model by running:
```
python fortest.py
```

This will compare 5 models, track experiments in MLflow, and save the best model as model_pipeline.pkl

2. Run the prediction API using:
```
python app.py
```

By default, FastAPI will run on port 8000.

3. Navigate to URL http://localhost:8000/docs

You should be able to view the Swagger API documentation.

## Docker Deployment

1. Build the Docker image:
```
docker build -t sales-forecasting .
```

2. Run the container:
```
docker run -d -p 8000:8000 sales-forecasting
```

## Model Performance

Compared 5 models: XGBoost, LSTM, Random Forest, Gradient Boosting, Ridge

Best Model: XGBoost with R² = 0.90

## Author

Soumya Sree B.M. - [LinkedIn](https://www.linkedin.com/in/soumyasree-bm)
