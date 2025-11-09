from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

def initialize_model(model_path="sentiment-distilbert"):
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Set up device (CPU/GPU/MPS)
    device = torch.device("cuda" if torch.cuda.is_available() else 
                         "mps" if torch.backends.mps.is_available() else 
                         "cpu")
    print(f"Using device: {device}")
    
    # Move model to device
    model.to(device)
    
    return tokenizer, model, device

def predict_sentiment(text, tokenizer, model, device):
    # Tokenize and prepare input
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    
    # Get prediction
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)
        prediction = torch.argmax(probabilities, dim=1)
        confidence = probabilities[0][prediction[0]].item()
    
    # Map prediction to sentiment
    sentiment = "positive" if prediction.item() == 1 else "negative"
    
    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": confidence
    }

if __name__ == "__main__":
    # Initialize
    try:
        tokenizer, model, device = initialize_model()
        print("✅ Model initialized successfully!")
        
        # Test with some examples
        examples = [
            "This movie was absolutely fantastic!",
            "I really didn't enjoy this film at all.",
            "The acting was superb and the story was engaging."
        ]
        
        print("\nTesting with example sentences:")
        for text in examples:
            result = predict_sentiment(text, tokenizer, model, device)
            print(f"\nText: {result['text']}")
            print(f"Sentiment: {result['sentiment']}")
            print(f"Confidence: {result['confidence']:.2%}")
            
        print("\nTo use in your code:")
        print("from use_model import initialize_model, predict_sentiment")
        print("tokenizer, model, device = initialize_model()")
        print('result = predict_sentiment("Your text here", tokenizer, model, device)')
        
    except Exception as e:
        print(f"❌ Error initializing model: {str(e)}")