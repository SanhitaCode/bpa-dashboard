# BPA Dashboard

AI-Powered Business Process Automation Dashboard.
Built by Sanhita Banik | Dayananda Sagar University | 2026

## Project Overview
This project is a Flask-based web application that uses Machine Learning to analyze, classify, and predict business process bottlenecks. It directly demonstrates the practical implementation of the research paper 'Multi-Agent AI Systems for Business Process Automation' accepted at ICNCW 2026.

## Technologies Used
- Backend: Flask, Python
- ML: Scikit-learn (RandomForest)
- Data Processing: Pandas, NumPy
- Frontend: HTML, Bootstrap 5, Chart.js

## How to Run Locally

1. Create a virtual environment and install dependencies:
```bash
pip install -r requirements.txt
```

2. Generate the synthetic dataset:
```bash
python data/generate_data.py
```

3. Train the model:
```bash
python -c "from app.model import BPAModel; BPAModel().train('data/processes.csv')"
```

4. Run unit tests:
```bash
pytest tests/ -v
```

5. Start the web app:
```bash
python run.py
```

Go to `http://localhost:5000` to view the dashboard.
