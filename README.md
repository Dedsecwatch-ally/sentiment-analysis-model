# Sentiment Analysis Model

This is a sentiment analysis model built using DistilBERT, fine-tuned on the IMDB dataset. It can analyze text and determine whether the sentiment is positive or negative.

## Project Structure
- `train_sentiment.py`: Script for training the sentiment analysis model
- `inference.py`: Script for making predictions using the trained model
- `app.py`: Flask web server for the sentiment analysis API
- `use_model.py`: Utility functions for model initialization and prediction
- `templates/`: Contains HTML templates for the web interface
- `static/`: Contains CSS and other static files
- `sentiment-distilbert/`: Contains the trained model files
- `requirements.txt`: List of Python dependencies

## Setup Instructions

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the web interface:
```bash
python app.py
```

4. Access the web interface at: http://localhost:5001

## Using the Model

### Through the Web Interface
1. Open http://localhost:5001 in your browser
2. Enter text in the text box
3. Click "Analyze Sentiment"
4. View the results with confidence scores

### Through Python Code
```python
from use_model import initialize_model, predict_sentiment

# Initialize the model
tokenizer, model, device = initialize_model()

# Make predictions
text = "Your text here"
result = predict_sentiment(text, tokenizer, model, device)
print(result)
```

## Model Details
- Base Model: distilbert-base-uncased
- Training Data: IMDB Movie Reviews
- Output: Binary classification (Positive/Negative) with confidence scores
- Performance: High accuracy with confidence scores typically above 90%

## Files Included
- All source code files
- Trained model weights and configuration
- Web interface files
- Requirements file
- Documentation

## Note
This is a development server. For production deployment, consider:
- Using a production WSGI server (e.g., gunicorn)
- Adding authentication
- Setting up HTTPS
- Implementing rate limiting