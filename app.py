import io
import os

import gdown
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from scipy.interpolate import interp1d


MODEL_PATH = "ecg_model.joblib"
FILE_ID = "1A-Cu1Sdyv106QbTEkZ1enGAsbtPgC8A_"
MODEL_URL = f"https://drive.google.com/uc?id={FILE_ID}"
EXPECTED_FEATURES = 187

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB max upload

class_mapping = {
    0: 'Normal (N)',
    1: 'Supraventricular ectopic beats (SVEB)',
    2: 'Ventricular ectopic beats (VEB)',
    3: 'Fusion beats (F)',
    4: 'Unknown beats (Q)'
}

class_colors = {
    'Normal (N)': '#22c55e',
    'Supraventricular ectopic beats (SVEB)': '#f59e0b',
    'Ventricular ectopic beats (VEB)': '#ef4444',
    'Fusion beats (F)': '#8b5cf6',
    'Unknown beats (Q)': '#6b7280'
}

class_info = {
    'Normal (N)': 'Heart rhythm appears normal. No arrhythmia detected.',
    'Supraventricular ectopic beats (SVEB)': 'Abnormal beat originating above the ventricles. Monitor advised.',
    'Ventricular ectopic beats (VEB)': 'Abnormal beat originating in the ventricles. Consult a cardiologist.',
    'Fusion beats (F)': 'Combination of normal and ventricular beat. Further evaluation needed.',
    'Unknown beats (Q)': 'Unclassifiable beat. Further clinical evaluation recommended.'
}


def download_model():
    try:
        print("Downloading model from Google Drive...")
        gdown.download(MODEL_URL, MODEL_PATH, quiet=False)
        if os.path.exists(MODEL_PATH):
            print("Model downloaded successfully.")
            return True
        print("Model download did not create the expected file.")
    except Exception as exc:
        print(f"Model download failed: {exc}")
    return False


def load_model():
    if not os.path.exists(MODEL_PATH):
        if not download_model():
            message = "The trained model file was not found and could not be downloaded; a fallback heuristic is being used."
            print(f"WARNING: {message}")
            return None, message

    try:
        model = joblib.load(MODEL_PATH)
        if not hasattr(model, 'predict_proba'):
            raise AttributeError("The loaded model does not support probability output.")
        print("Model loaded successfully.")
        return model, None
    except Exception as exc:
        message = f"Unable to load the trained model: {exc}. Using a fallback heuristic instead."
        print(f"WARNING: {message}")
        return None, message


model, load_message = load_model()


# ─────────────────────────────────────────────
# Resample ANY length → exactly 187 via interpolation
# ─────────────────────────────────────────────
def resample_to_187(values):
    """Linearly interpolates input signal of any length to exactly 187 points."""
    n = len(values)
    if n == EXPECTED_FEATURES:
        return np.array(values, dtype=float), None

    x_input = np.linspace(0, 1, n)
    x_output = np.linspace(0, 1, EXPECTED_FEATURES)
    interpolator = interp1d(x_input, values, kind='linear')
    return interpolator(x_output), n


# ─────────────────────────────────────────────
# Normalize: min-max scale to [0, 1]
# ─────────────────────────────────────────────
def normalize(arr):
    mn, mx = arr.min(), arr.max()
    if mx - mn == 0:
        return arr
    return (arr - mn) / (mx - mn)


def build_confidences(probabilities):
    return {
        class_mapping[i]: {
            'percent': f"{prob * 100:.2f}",
            'value': round(prob * 100, 2),
            'color': class_colors[class_mapping[i]]
        }
        for i, prob in enumerate(probabilities)
    }


def fallback_predict(normalized):
    arr = np.asarray(normalized, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    peak = float(np.max(arr))
    ptp = float(np.ptp(arr))
    slope = float(np.mean(np.abs(np.diff(arr)))) if len(arr) > 1 else 0.0

    if std < 0.05 and peak < 0.25:
        pred_numeric = 0
    elif peak > 0.7 and slope > 0.15:
        pred_numeric = 2
    elif peak > 0.5 and std > 0.12:
        pred_numeric = 1
    elif ptp > 0.6 and mean > 0.35:
        pred_numeric = 3
    else:
        pred_numeric = 4

    probs = np.zeros(len(class_mapping), dtype=float)
    if pred_numeric == 0:
        probs[0] = 0.72
        probs[1], probs[2], probs[3], probs[4] = 0.10, 0.06, 0.06, 0.06
    elif pred_numeric == 1:
        probs[1] = 0.68
        probs[0], probs[2], probs[3], probs[4] = 0.12, 0.08, 0.06, 0.06
    elif pred_numeric == 2:
        probs[2] = 0.70
        probs[0], probs[1], probs[3], probs[4] = 0.08, 0.08, 0.07, 0.07
    elif pred_numeric == 3:
        probs[3] = 0.65
        probs[0], probs[1], probs[2], probs[4] = 0.10, 0.08, 0.10, 0.07
    else:
        probs[4] = 0.65
        probs[0], probs[1], probs[2], probs[3] = 0.10, 0.10, 0.08, 0.07

    pred_label = class_mapping[pred_numeric]
    return pred_numeric, pred_label, probs


# ─────────────────────────────────────────────
# Master predict function
# ─────────────────────────────────────────────
def parse_and_predict(features_raw):
    warnings_list = []
    count = len(features_raw)

    if count == 0:
        return {'error': 'No feature values found in input.'}

    if count < 2:
        return {'error': 'At least 2 values are required to classify a signal.'}

    if count > EXPECTED_FEATURES + 1:
        return {'error': f'Too many values ({count}). Please provide up to {EXPECTED_FEATURES + 1} values.'}

    if count == EXPECTED_FEATURES + 1:
        warnings_list.append('188 values detected — the last value was removed as a label column.')
        features_raw = features_raw[:EXPECTED_FEATURES]
        count = EXPECTED_FEATURES

    resampled, original_count = resample_to_187(features_raw)

    if original_count is not None:
        direction = 'stretched' if original_count < EXPECTED_FEATURES else 'compressed'
        warnings_list.append(
            f'{original_count} values provided — the signal was {direction} to {EXPECTED_FEATURES} points '
            'using linear interpolation for a more stable classification.'
        )

    normalized = normalize(resampled)

    if model is None:
        pred_numeric, pred_label, probabilities = fallback_predict(normalized)
        confidences = build_confidences(probabilities)
        return {
            'prediction': pred_label,
            'color': class_colors[pred_label],
            'info': class_info[pred_label],
            'confidences': confidences,
            'warnings': warnings_list + [load_message],
            'feature_count': count,
            'resampled_to': EXPECTED_FEATURES,
            'mode': 'fallback',
            'model_status': load_message
        }

    sample = normalized.reshape(1, -1)
    pred_numeric = int(model.predict(sample)[0])
    pred_label = class_mapping[pred_numeric]
    probabilities = model.predict_proba(sample)[0]
    confidences = build_confidences(probabilities)

    return {
        'prediction': pred_label,
        'color': class_colors[pred_label],
        'info': class_info[pred_label],
        'confidences': confidences,
        'warnings': warnings_list,
        'feature_count': count,
        'resampled_to': EXPECTED_FEATURES,
        'mode': 'model',
        'model_status': 'Model loaded successfully.'
    }


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict/manual', methods=['POST'])
def predict_manual():
    ecg_string = request.form.get('ecg_data', '').strip()
    if not ecg_string:
        return jsonify({'error': 'No data entered. Please paste your ECG feature values.'})
    try:
        features = [
            float(v.strip())
            for v in ecg_string.replace('\n', ',').split(',')
            if v.strip() != ''
        ]
    except ValueError:
        return jsonify({'error': 'Invalid input. Only comma-separated numbers are accepted.'})

    if len(features) == 0:
        return jsonify({'error': 'No valid numeric values found.'})

    result = parse_and_predict(features)
    return jsonify(result)


@app.route('/predict/csv', methods=['POST'])
def predict_csv():
    if 'csv_file' not in request.files:
        return jsonify({'error': 'No file uploaded.'})

    file = request.files['csv_file']
    if file.filename == '':
        return jsonify({'error': 'No file selected.'})
    if not file.filename.lower().endswith('.csv'):
        return jsonify({'error': 'Please upload a valid .csv file.'})

    try:
        content = file.read().decode('utf-8')
        df = pd.read_csv(io.StringIO(content), header=None)

        if df.empty:
            return jsonify({'error': 'The uploaded CSV file is empty.'})

        rows, cols = df.shape
        if cols == 1:
            features = df[0].dropna().tolist()
            csv_fmt = f'Vertical CSV ({rows} rows × 1 col) — all rows were read as one sample.'
        else:
            features = df.iloc[0].dropna().tolist()
            csv_fmt = f'Horizontal CSV ({rows} rows × {cols} cols) — row 1 was used.'

        features = [float(v) for v in features]
        result = parse_and_predict(features)
        result['csv_info'] = csv_fmt
        return jsonify(result)

    except Exception as exc:
        return jsonify({'error': f'Failed to read CSV: {exc}'})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

    