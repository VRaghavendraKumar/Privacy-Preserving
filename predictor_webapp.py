from flask import Flask, render_template_string, request
import pickle
import numpy as np
import os

app = Flask(__name__)

HTML = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Diabetes Sugar Level Predictor</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background: #f8fafc; }
        .container { max-width: 600px; margin-top: 50px; }
        .card { box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
        .result-box { font-size: 1.5rem; font-weight: bold; color: #0d6efd; }
        .error-box { color: #dc3545; font-weight: bold; }
    </style>
</head>
<body>
<div class="container">
    <div class="card p-4">
        <h2 class="mb-4 text-center">Diabetes Sugar Level Predictor</h2>
        <form method="post">
            <div class="row g-3">
                {% for i in range(10) %}
                <div class="col-md-6">
                    <label for="f{{i}}" class="form-label">Feature {{ i+1 }}</label>
                    <input type="number" step="any" class="form-control" id="f{{i}}" name="f{{i}}" required value="{{ request.form.get('f' ~ i, '') }}">
                </div>
                {% endfor %}
            </div>
            <div class="d-grid mt-4">
                <button type="submit" class="btn btn-primary btn-lg">Predict Sugar Level</button>
            </div>
        </form>
        {% if prediction is not none %}
            <div class="alert alert-success mt-4 text-center result-box">
                Predicted Sugar Level: {{ prediction }}
            </div>
        {% endif %}
        {% if error %}
            <div class="alert alert-danger mt-4 text-center error-box">
                {{ error }}
            </div>
        {% endif %}
        <div class="mt-3 text-muted text-center" style="font-size:0.95em;">Model: Federated Learning | Data: Diabetes Dataset</div>
    </div>
</div>
</body>
</html>
'''

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None
    if request.method == 'POST':
        if not os.path.exists('final_weights.pkl'):
            error = 'Model weights file (final_weights.pkl) not found. Please train the model first.'
        else:
            try:
                with open('final_weights.pkl', 'rb') as f:
                    data = pickle.load(f)
                weights = data['weights']
                X_mean = data['X_mean']
                X_std = data['X_std']
                y_mean = data['y_mean']
                y_std = data['y_std']
                features = [float(request.form[f'f{i}']) for i in range(10)]
                X = np.array(features)
                X_norm = (X - X_mean) / X_std
                X_input = np.append(X_norm, 1.0)  # Add intercept
                pred_norm = np.dot(X_input, weights)
                pred = pred_norm * y_std + y_mean
                prediction = round(float(pred), 2)
            except Exception as e:
                error = f'Prediction error: {e}'
    return render_template_string(HTML, prediction=prediction, error=error, request=request)

if __name__ == '__main__':
    app.run(debug=True)
