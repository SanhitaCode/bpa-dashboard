import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

class BPAModel:
    def __init__(self):
        self.model = None
        self.feature_columns = [
            'department', 'process_type', 'priority', 'num_steps',
            'resources_assigned', 'time_taken_hrs', 'error_rate', 'repetition_score'
        ]
        self.encoders = {}

    def preprocess(self, df):
        df_processed = df.copy()
        categorical_cols = ['department', 'process_type', 'priority']
        
        for col in categorical_cols:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                df_processed[col] = self.encoders[col].fit_transform(df_processed[col])
            else:
                # Handle unexpected labels safely by assigning to unseen category if necessary, 
                # but for this demo standard transform is adequate.
                try:
                    df_processed[col] = self.encoders[col].transform(df_processed[col])
                except ValueError:
                    df_processed[col] = 0
        return df_processed

    def train(self, data_path):
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
        
        X = df[self.feature_columns]
        y = df['status']
        
        X_processed = self.preprocess(X)
        
        X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
        
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Model trained. Accuracy: {acc:.2f}")
        
        os.makedirs(os.path.dirname('models/bpa_model.pkl'), exist_ok=True)
        # Save model and encoders
        with open('models/bpa_model.pkl', 'wb') as f:
            pickle.dump({'model': self.model, 'encoders': self.encoders}, f)
        print("Model saved to models/bpa_model.pkl")

    def _load_model(self):
        if not os.path.exists('models/bpa_model.pkl'):
            raise FileNotFoundError("Model file not found. Train the model first.")
        with open('models/bpa_model.pkl', 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.encoders = data['encoders']

    def predict(self, input_dict):
        if self.model is None:
            self._load_model()
            
        df = pd.DataFrame([input_dict])
        df_processed = self.preprocess(df)
        
        # Calculate Automation Score (0-100)
        # Using probabilistic prediction for 'Bottleneck' class as proxy for automation priority
        probs = self.model.predict_proba(df_processed)[0]
        # Classes are usually sorted lexicographically: At-Risk, Bottleneck, Efficient
        classes = list(self.model.classes_)
        bottleneck_idx = classes.index('Bottleneck')
        at_risk_idx = classes.index('At-Risk')
        
        # Calculate custom score prioritizing high error, time and repetition
        score = (df_processed['error_rate'].iloc[0] * 100) * 0.4 + \
                (df_processed['repetition_score'].iloc[0] * 100) * 0.4 + \
                min((df_processed['time_taken_hrs'].iloc[0] / 40.0) * 100, 100) * 0.2
        
        # Boost score using model probability
        score += probs[bottleneck_idx] * 30 + probs[at_risk_idx] * 10
        score = min(max(int(score), 0), 100) # clamp between 0 and 100
        
        prediction = self.model.predict(df_processed)[0]
        return prediction, score

    def get_insights(self, df):
        if self.model is None:
            try:
                self._load_model()
            except FileNotFoundError:
                pass # Can't fully compute some dynamic insights without model, fallback logic

        # Count by status
        status_counts = df['status'].value_counts().to_dict()
        
        # Average time by department
        dept_time = df.groupby('department')['time_taken_hrs'].mean().to_dict()
        
        # Top 5 bottleneck
        bottlenecks = df[df['status'] == 'Bottleneck'].sort_values(by='time_taken_hrs', ascending=False).head(5)
        top_bottlenecks = bottlenecks.to_dict('records')
        
        return {
            'status_counts': status_counts,
            'dept_time': dept_time,
            'top_bottlenecks': top_bottlenecks,
            'total': len(df)
        }
