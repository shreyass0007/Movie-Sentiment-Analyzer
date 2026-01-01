from flask import Flask, request, jsonify, render_template
from src.inference import SentimentPredictor
import traceback

app = Flask(__name__)

# Initialize predictor
# We initialize it here so it loads once at startup
try:
    predictor = SentimentPredictor()
except Exception as e:
    print(f"Failed to initialize predictor: {e}")
    predictor = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not predictor:
        return jsonify({"error": "Model not loaded properly."}), 500

    try:
        data = request.get_json(force=True)
        text = data.get('text')
        
        if not text:
            return jsonify({"error": "No text provided."}), 400
            
        result = predictor.predict(text)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
