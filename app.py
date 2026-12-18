"""Cotton Leaf Disease Detection - Flask backend.
Run:  python app.py   then open http://127.0.0.1:5000
Needs models/cotton_model_final.keras (copy it from Google Drive)."""
import io, json, os
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CLASSES = ['Bacterial_Blight', 'Curl_Virus', 'Healthy',
                   'Herbicide_Growth_Damage', 'Leaf_Hopper_Jassids', 'Leaf_Redding']

model = tf.keras.models.load_model(os.path.join(BASE, 'models', 'cotton_model_final.keras'))
cn_path = os.path.join(BASE, 'models', 'class_names.json')
class_names = json.load(open(cn_path)) if os.path.exists(cn_path) else DEFAULT_CLASSES

app = Flask(__name__, static_folder='static', static_url_path='/static')

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/results/<path:name>')
def results(name):
    return send_from_directory(os.path.join('static', 'results'), name)

@app.route('/predict', methods=['POST'])
def predict():
    f = request.files.get('image')
    if f is None:
        return jsonify(error='No image uploaded'), 400
    try:
        img = Image.open(io.BytesIO(f.read())).convert('RGB').resize((224, 224), Image.BILINEAR)
    except Exception:
        return jsonify(error='Could not read this file as an image'), 400
    # Same preprocessing as the notebook (Step 28): raw 0-255 pixels, 224x224.
    # EfficientNetV2 rescales internally, so do NOT divide by 255 here.
    arr = np.expand_dims(np.asarray(img, dtype='float32'), 0)
    probs = model.predict(arr, verbose=0)[0]
    i = int(np.argmax(probs))
    return jsonify(label=class_names[i], confidence=float(probs[i]),
                   probs=[{'label': c, 'p': float(p)} for c, p in zip(class_names, probs)])

if __name__ == '__main__':
    app.run(debug=False, port=5000)
