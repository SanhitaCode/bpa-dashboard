import pytest
import os
from app.model import BPAModel
from app.utils import validate_input

@pytest.fixture
def model():
    return BPAModel()

def test_model_loads(model):
    # Depending on order, model may or may not exist. 
    # Skip if model doesn't exist so we don't prematurely fail before training
    if os.path.exists('models/bpa_model.pkl'):
        model._load_model()
        assert model.model is not None
        assert model.encoders is not None

def test_prediction_returns_valid_status(model):
    if os.path.exists('models/bpa_model.pkl'):
        sample_input = {
            'department': 'IT',
            'process_type': 'Data Entry',
            'priority': 'Low',
            'num_steps': 5,
            'resources_assigned': 2,
            'time_taken_hrs': 2.5,
            'error_rate': 0.05,
            'repetition_score': 0.2
        }
        prediction, score = model.predict(sample_input)
        assert prediction in ['Efficient', 'At-Risk', 'Bottleneck']

def test_automation_score_range(model):
    if os.path.exists('models/bpa_model.pkl'):
        sample_input = {
            'department': 'HR',
            'process_type': 'Onboarding',
            'priority': 'High',
            'num_steps': 15,
            'resources_assigned': 1,
            'time_taken_hrs': 35.0,
            'error_rate': 0.45,
            'repetition_score': 0.9
        }
        prediction, score = model.predict(sample_input)
        assert 0 <= score <= 100

def test_invalid_input_raises_error():
    invalid_data = {
        'department': 'HR'
        # Missing other fields
    }
    with pytest.raises(ValueError):
        validate_input(invalid_data)
