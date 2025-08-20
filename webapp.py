from flask import Flask, render_template_string, request, redirect, url_for
import subprocess
import threading
import time
import os
import pickle
import numpy as np

app = Flask(__name__)

# Globals to manage processes and logs
server_process = None
client_processes = []
logs = []
training_thread = None
training_done = False
weights_file = 'final_weights.pkl'  # Server should write this at the end

# HTML templates (inline for simplicity)
INDEX_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>Federated Learning Web App</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .logbox { background: #f4f4f4; border: 1px solid #ccc; padding: 10px; height: 300px; overflow-y: scroll; }
        .section { margin-bottom: 30px; }
        .btn { padding: 10px 20px; background: #007bff; color: #fff; border: none; border-radius: 4px; cursor: pointer; }
        .btn:disabled { background: #aaa; }
    </style>
</head>
<body>
    <h1>Federated Learning Web App</h1>
    <div class="section">
        <form method="post" action="/start_training">
            <button class="btn" type="submit" {% if training %}disabled{% endif %}>Start Training</button>
            {% if training %}<span>Training in progress...</span>{% endif %}
            {% if done %}<span style="color:green;">Training complete!</span>{% endif %}
        </form>
    </div>
    <div class="section">
        <h2>Logs</h2>
        <div class="logbox" id="logbox">{{ logs|safe }}</div>
    </div>
    <div class="section">
        <h2>Predict New Patient's Sugar Level</h2>
        <form method="post" action="/predict">
            {% for i in range(10) %}
                <label>Feature {{ i+1 }}: <input name="f{{i}}" type="number" step="any" required></label><br>
            {% endfor %}
            <button class="btn" type="submit" {% if not done %}disabled{% endif %}>Predict</button>
        </form>
        {% if prediction is not none %}
            <h3>Predicted Sugar Level: <span style="color:blue;">{{ prediction }}</span></h3>
        {% endif %}
        {% if error %}<div style="color:red;">{{ error }}</div>{% endif %}
    </div>
    <script>
        setInterval(function() {
            fetch('/logs').then(r => r.text()).then(txt => {
                document.getElementById('logbox').innerHTML = txt;
            });
        }, 2000);
    </script>
</body>
</html>
'''

def stream_output(process, prefix):
    """Read process output and append to logs."""
    for line in iter(process.stdout.readline, b''):
        logs.append(f"{prefix}: {line.decode(errors='ignore').rstrip()}")
    process.stdout.close()

def run_training():
    global server_process, client_processes, training_done
    logs.clear()
    training_done = False
    # Remove old weights file if exists
    if os.path.exists(weights_file):
        os.remove(weights_file)
    # Start server
    server_process = subprocess.Popen(['python', 'server.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    threading.Thread(target=stream_output, args=(server_process, 'SERVER'), daemon=True).start()
    time.sleep(2)  # Give server time to start
    # Start 3 clients
    client_processes.clear()
    for i in range(3):
        p = subprocess.Popen(['python', 'client.py', str(i)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        client_processes.append(p)
        threading.Thread(target=stream_output, args=(p, f'CLIENT{i+1}'), daemon=True).start()
        time.sleep(1)
    # Wait for server to finish
    server_process.wait()
    for p in client_processes:
        p.wait()
    training_done = True
    logs.append('--- Training complete! ---')

def get_logs():
    return '<br/>'.join(logs[-300:])  # Show last 300 lines

@app.route('/', methods=['GET'])
def index():
    prediction = None
    error = None
    return render_template_string(INDEX_HTML, logs=get_logs(), training=not training_done and bool(logs), done=training_done, prediction=prediction, error=error)

@app.route('/start_training', methods=['POST'])
def start_training():
    global training_thread
    if training_thread is None or not training_thread.is_alive():
        training_thread = threading.Thread(target=run_training, daemon=True)
        training_thread.start()
    return redirect(url_for('index'))

@app.route('/logs')
def logs_route():
    return get_logs()

@app.route('/predict', methods=['POST'])
def predict():
    prediction = None
    error = None
    if not os.path.exists(weights_file):
        error = 'Model not trained yet or weights file missing.'
    else:
        try:
            # Load weights and normalization params
            with open(weights_file, 'rb') as f:
                data = pickle.load(f)
            weights = data['weights']
            X_mean = data['X_mean']
            X_std = data['X_std']
            y_mean = data['y_mean']
            y_std = data['y_std']
            # Get input features
            features = [float(request.form[f'f{i}']) for i in range(10)]
            # Normalize
            X = np.array(features)
            X_norm = (X - X_mean) / X_std
            X_input = np.append(X_norm, 1.0)  # Add intercept
            # Predict (normalized)
            pred_norm = np.dot(X_input, weights)
            # Inverse transform
            pred = pred_norm * y_std + y_mean
            prediction = round(float(pred), 2)
        except Exception as e:
            error = f'Prediction error: {e}'
    return render_template_string(INDEX_HTML, logs=get_logs(), training=not training_done and bool(logs), done=training_done, prediction=prediction, error=error)

if __name__ == '__main__':
    app.run(debug=True) 