# small base image with Python; match your myenv version
FROM python:3.12-slim

# folder inside the container where everything goes
WORKDIR /app

# system library XGBoost needs
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# copy requirements first, so installed libraries are cached
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy only what the app needs
COPY app/ app/
COPY models/final_model.joblib models/

# the port Streamlit uses
EXPOSE 8501

# start the app, reachable from outside the container
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]