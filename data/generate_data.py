import pandas as pd
import numpy as np
import os

def generate_dataset():
    np.random.seed(42)
    n_samples = 500
    
    departments = ['HR', 'Finance', 'Operations', 'IT', 'Sales']
    process_types = ['Approval', 'Data Entry', 'Reporting', 'Onboarding', 'Invoicing']
    priorities = ['Low', 'Medium', 'High']
    
    data = {
        'department': np.random.choice(departments, n_samples),
        'process_type': np.random.choice(process_types, n_samples),
        'priority': np.random.choice(priorities, n_samples, p=[0.2, 0.5, 0.3]),
        'num_steps': np.random.randint(1, 21, n_samples),
        'resources_assigned': np.random.randint(1, 11, n_samples),
        'time_taken_hrs': np.random.uniform(0.5, 40.0, n_samples).round(2),
        'error_rate': np.random.uniform(0.0, 0.5, n_samples).round(3),
        'repetition_score': np.random.uniform(0.0, 1.0, n_samples).round(2)
    }
    
    df = pd.DataFrame(data)
    
    # Target Logic
    def generate_status(row):
        score = 0
        if row['num_steps'] > 10: score += 1
        if row['time_taken_hrs'] > 15: score += 2
        if row['error_rate'] > 0.15: score += 2
        if row['repetition_score'] > 0.7: score += 1
        if row['priority'] == 'High': score += 1
        
        if score <= 2:
            return 'Efficient'
        elif score <= 4:
            return 'At-Risk'
        else:
            return 'Bottleneck'
            
    df['status'] = df.apply(generate_status, axis=1)
    
    os.makedirs(os.path.dirname('data/processes.csv'), exist_ok=True)
    df.to_csv('data/processes.csv', index=False)
    print("Dataset generated at data/processes.csv with 500 rows.")

if __name__ == '__main__':
    generate_dataset()
