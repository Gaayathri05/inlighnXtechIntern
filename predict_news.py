import numpy as np
import pickle
import re
import warnings
warnings.filterwarnings('ignore')

# TensorFlow and Keras imports
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# NLTK for text preprocessing
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4', quiet=True)

print("=" * 70)
print("FAKE NEWS DETECTION - INTERACTIVE PREDICTION")
print("=" * 70)

# ==================== LOAD MODEL AND TOKENIZER ====================
def load_resources():
    """Load the trained model, tokenizer, and configuration"""
    print("\n[Loading Resources...]")
    
    try:
        # Load model
        model = load_model('fake_news_model.h5')
        print("✓ Model loaded successfully")
        
        # Load tokenizer
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        print("✓ Tokenizer loaded successfully")
        
        # Load configuration
        with open('model_config.pkl', 'rb') as f:
            config = pickle.load(f)
        print("✓ Configuration loaded successfully")
        
        return model, tokenizer, config
    
    except FileNotFoundError as e:
        print("\n✗ Error: Model files not found!")
        print("\nPlease run 'train_model.py' first to train the model.")
        print("\nRequired files:")
        print("  - fake_news_model.h5")
        print("  - tokenizer.pkl")
        print("  - model_config.pkl")
        return None, None, None
    except Exception as e:
        print(f"\n✗ Error loading resources: {str(e)}")
        return None, None, None

# ==================== TEXT PREPROCESSING ====================
def preprocess_text(text):
    """Clean and preprocess text data"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    return ' '.join(words)

# ==================== PREDICTION ====================
def predict_news(text, model, tokenizer, max_len):
    """Predict if news is FAKE or REAL"""
    # Preprocess
    processed_text = preprocess_text(text)
    
    # Check if text is empty after preprocessing
    if not processed_text:
        return None, "Text is empty after preprocessing"
    
    # Tokenize and pad
    sequence = tokenizer.texts_to_sequences([processed_text])
    padded = pad_sequences(sequence, maxlen=max_len, padding='post')
    
    # Predict
    prediction = model.predict(padded, verbose=0)[0][0]
    
    return prediction, None

def display_prediction(prediction, confidence_threshold=0.5):
    """Display prediction results with confidence"""
    if prediction > confidence_threshold:
        label = "FAKE"
        confidence = prediction * 100
        emoji = "🚨"
        color_start = "\033[91m"  # Red
    else:
        label = "REAL"
        confidence = (1 - prediction) * 100
        emoji = "✓"
        color_start = "\033[92m"  # Green
    
    color_end = "\033[0m"  # Reset color
    
    print("\n" + "=" * 60)
    print(f"{emoji}  PREDICTION RESULT {emoji}")
    print("=" * 60)
    print(f"{color_start}Classification: {label}{color_end}")
    print(f"Confidence: {confidence:.2f}%")
    
    # Confidence level interpretation
    if confidence >= 90:
        certainty = "Very High"
    elif confidence >= 75:
        certainty = "High"
    elif confidence >= 60:
        certainty = "Moderate"
    else:
        certainty = "Low"
    
    print(f"Certainty Level: {certainty}")
    print("=" * 60)
    
    # Additional context
    if label == "FAKE" and confidence >= 75:
        print("⚠️  Warning: This article shows strong signs of being fake news.")
        print("   Verify from multiple trusted sources before sharing.")
    elif label == "FAKE" and confidence < 75:
        print("⚠️  Caution: This article may contain misleading information.")
        print("   Consider fact-checking before accepting as true.")
    elif label == "REAL" and confidence >= 75:
        print("✓  This article appears to be legitimate news.")
        print("   Still recommended to verify from original sources.")
    else:
        print("ℹ️  The model is uncertain about this classification.")
        print("   Please verify from multiple credible sources.")

# ==================== BATCH PREDICTION ====================
def predict_from_file(file_path, model, tokenizer, max_len):
    """Predict multiple articles from a text file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            articles = f.readlines()
        
        print(f"\n[Processing {len(articles)} articles from file...]")
        
        results = []
        for i, article in enumerate(articles, 1):
            article = article.strip()
            if not article:
                continue
            
            prediction, error = predict_news(article, model, tokenizer, max_len)
            
            if error:
                print(f"\nArticle {i}: Error - {error}")
                continue
            
            label = "FAKE" if prediction > 0.5 else "REAL"
            confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
            
            results.append({
                'article_num': i,
                'text': article[:100] + "..." if len(article) > 100 else article,
                'prediction': label,
                'confidence': confidence
            })
            
            print(f"Article {i}: {label} ({confidence:.2f}%)")
        
        return results
    
    except FileNotFoundError:
        print(f"\n✗ File not found: {file_path}")
        return None
    except Exception as e:
        print(f"\n✗ Error reading file: {str(e)}")
        return None

# ==================== MAIN INTERACTIVE MODE ====================
def interactive_mode(model, tokenizer, max_len):
    """Interactive prediction mode"""
    print("\n" + "=" * 70)
    print("INTERACTIVE PREDICTION MODE")
    print("=" * 70)
    print("\nOptions:")
    print("  1. Enter a news article manually")
    print("  2. Predict from a text file (one article per line)")
    print("  3. Quick test with sample articles")
    print("  4. Exit")
    print("\n" + "-" * 70)
    
    sample_articles = [
        "Scientists at MIT have developed a new breakthrough in quantum computing that could revolutionize the field",
        "SHOCKING: Celebrities are secretly reptilian aliens controlling humanity!!!",
        "Local government announces new infrastructure project to improve city transportation",
        "You won't BELIEVE this one weird trick that doctors don't want you to know!!!",
        "Climate researchers publish new findings on renewable energy efficiency"
    ]
    
    while True:
        print("\n" + "=" * 70)
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == '1':
            # Manual input
            print("\n" + "-" * 70)
            print("Enter your news article below:")
            print("(Press Enter twice to submit, or type 'back' to return)")
            print("-" * 70)
            
            lines = []
            while True:
                line = input()
                if line.lower() == 'back':
                    break
                if line == '' and lines:
                    break
                if line:
                    lines.append(line)
            
            if not lines:
                continue
            
            text = ' '.join(lines)
            prediction, error = predict_news(text, model, tokenizer, max_len)
            
            if error:
                print(f"\n✗ Error: {error}")
                continue
            
            display_prediction(prediction)
        
        elif choice == '2':
            # File input
            file_path = input("\nEnter file path: ").strip()
            predict_from_file(file_path, model, tokenizer, max_len)
        
        elif choice == '3':
            # Quick test
            print("\n[Testing with sample articles...]")
            for i, article in enumerate(sample_articles, 1):
                print(f"\n--- Sample Article {i} ---")
                print(f"Text: {article}")
                prediction, _ = predict_news(article, model, tokenizer, max_len)
                display_prediction(prediction)
                
                if i < len(sample_articles):
                    cont = input("\nPress Enter for next article (or 'q' to stop): ")
                    if cont.lower() == 'q':
                        break
        
        elif choice == '4':
            print("\n" + "=" * 70)
            print("Thank you for using the Fake News Detector!")
            print("Stay informed and verify your sources!")
            print("=" * 70)
            break
        
        else:
            print("\n✗ Invalid option. Please select 1-4.")

# ==================== MAIN EXECUTION ====================
def main():
    # Load resources
    model, tokenizer, config = load_resources()
    
    if model is None:
        return
    
    max_len = config['max_len']
    
    print("\n✓ All resources loaded successfully!")
    print(f"✓ Model ready for predictions (Max sequence length: {max_len})")
    
    # Start interactive mode
    interactive_mode(model, tokenizer, max_len)

if __name__ == "__main__":
    main()