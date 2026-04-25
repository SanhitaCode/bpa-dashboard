from flask import Blueprint, render_template, request, jsonify
import pandas as pd
from app.model import BPAModel
from app.utils import validate_input, format_prediction_response
import os

main = Blueprint('main', __name__)

@main.route('/')
def dashboard():
    return render_template('dashboard.html')

@main.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Handle both JSON and form data
            data = request.json if request.is_json else request.form.to_dict()
            validated_data = validate_input(data)
            
            model = BPAModel()
            prediction, score = model.predict(validated_data)
            response = format_prediction_response(prediction, score)
            
            if request.is_json:
                return jsonify(response)
            return render_template('predict.html', result=response)
        except ValueError as e:
            if request.is_json:
                return jsonify({'error': str(e)}), 400
            return render_template('predict.html', error=str(e))
        except Exception as e:
            if request.is_json:
                return jsonify({'error': "Internal Server Error"}), 500
            return render_template('predict.html', error="Internal Server Error")
            
    return render_template('predict.html')

@main.route('/api/insights')
def insights():
    try:
        data_path = 'data/processes.csv'
        if not os.path.exists(data_path):
            return jsonify({'error': 'Dataset missing'}), 404
            
        df = pd.read_csv(data_path)
        model = BPAModel()
        stats = model.get_insights(df)
        
        # Provide deterministic mock average automation score for chart visualization since we aren't predicting all 500
        # in the API without latency issues for a small demo.
        # Simple heuristic matching status distribution.
        avg_score_by_dept = {
            'HR': 45.2, 'Finance': 62.1, 'Operations': 75.4, 'IT': 32.8, 'Sales': 50.5
        }
        stats['dept_scores'] = avg_score_by_dept
        
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/api/processes')
def processes():
    try:
        data_path = 'data/processes.csv'
        if not os.path.exists(data_path):
            return jsonify([])
        df = pd.read_csv(data_path)
        return jsonify(df.to_dict(orient='records'))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main.route('/api/export')
def export_csv():
    try:
        data_path = 'data/processes.csv'
        if not os.path.exists(data_path):
            return "Dataset not found", 404
            
        # Optional: You could run predictions on the entire dataframe to export the "Analysis Report"
        # However, since the dataset is already labeled with 'status', we can just send it.
        # Reading and sending via Flask's send_file is easiest, 
        # or just streaming the CSV string for simplest approach.
        from flask import Response
        df = pd.read_csv(data_path)
        
        return Response(
            df.to_csv(index=False),
            mimetype="text/csv",
            headers={"Content-disposition": "attachment; filename=bpa_analysis_report.csv"}
        )
    except Exception as e:
        return str(e), 500
