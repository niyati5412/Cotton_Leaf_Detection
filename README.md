# Cotton Leaf Disease Detection - Web App

1. Copy `cotton_model_final.keras` (and `class_names.json`) from Drive `Cotton_Project_v2/models/` into `models/`.
2. Copy `5_confusion_matrix.png` from Drive `Cotton_Project_v2/results/` into `static/results/`.
3. `pip install -r requirements.txt`
4. `python app.py` and open http://127.0.0.1:5000

If loading the model fails, install the same TensorFlow version Colab used
(in Colab run `print(tf.__version__)`, then `pip install tensorflow==<that version>`).
