def validate_input(data):
    required_fields = [
        'department', 'process_type', 'priority', 'num_steps',
        'resources_assigned', 'time_taken_hrs', 'error_rate', 'repetition_score'
    ]
    for field in required_fields:
        if field not in data or data[field] == '' or data[field] is None:
            raise ValueError(f"Missing required field: {field}")
            
    # Conversion and bounds checks
    try:
        data['num_steps'] = int(data['num_steps'])
        data['resources_assigned'] = int(data['resources_assigned'])
        data['time_taken_hrs'] = float(data['time_taken_hrs'])
        data['error_rate'] = float(data['error_rate'])
        data['repetition_score'] = float(data['repetition_score'])
    except ValueError as e:
        raise ValueError("Invalid number format provided.")
        
    return data

def format_prediction_response(prediction, score):
    color = "success"
    message = "Process running smoothly."
    
    if prediction == "At-Risk":
        color = "warning"
        message = "Consider optimizing this process soon."
    elif prediction == "Bottleneck":
        color = "danger"
        message = "High priority automation candidate!"
        
    return {
        "status": prediction,
        "score": score,
        "color": color,
        "message": message
    }
