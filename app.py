from flask import Flask, request, jsonify, render_template
from use_model import initialize_model, predict_sentiment

app = Flask(__name__)

# Initialize the model when the server starts
print("Initializing model...")
tokenizer, model, device = initialize_model()
print("Model initialized successfully!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    # Handle form data
    if request.form:
        text = request.form.get('text')
    # Handle JSON data
    else:
        try:
            data = request.get_json()
            text = data.get('text')
        except:
            return jsonify({"error": "Invalid JSON"}), 400

    if not text:
        return jsonify({"error": "No text provided"}), 400

    try:
        result = predict_sentiment(text, tokenizer, model, device)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)