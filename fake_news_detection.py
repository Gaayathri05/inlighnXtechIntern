"""
Fake News Detection Model - TRAINING SCRIPT
Run this file ONCE to train and save the model
File: train_model.py
"""

import numpy as np
import pandas as pd
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

# TensorFlow and Keras imports
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score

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
print("FAKE NEWS DETECTION - MODEL TRAINING")
print("=" * 70)

# ==================== CONFIGURATION ====================
MAX_WORDS = 10000  # Maximum number of words in vocabulary
MAX_LEN = 200      # Maximum length of each sequence
EMBEDDING_DIM = 128
BATCH_SIZE = 32
EPOCHS = 10

# ==================== DATA PREPROCESSING ====================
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

# ==================== LOAD AND PREPARE DATA ====================
def load_and_prepare_data(file_path):
    """Load dataset and prepare for training"""
    print("\n[1] Loading Dataset...")
    
    try:
        df = pd.read_csv(file_path)
        print(f"✓ Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Display first few rows
        print("\nDataset Preview:")
        print(df.head())
        
        # Show available columns
        print("\nAvailable columns:", df.columns.tolist())
        
        # Check for required columns
        if 'text' not in df.columns and 'title' not in df.columns:
            print("\n⚠ Dataset must have 'text' or 'title' column")
            return None
        
        if 'label' not in df.columns:
            print("\n⚠ Dataset must have 'label' column")
            return None
        
        # Use 'title' if 'text' doesn't exist
        if 'text' not in df.columns and 'title' in df.columns:
            print("\n✓ Using 'title' column as text data")
            df['text'] = df['title']
        
        # Handle missing values
        df = df.dropna(subset=['text', 'label'])
        
        # Clean label column - keep only FAKE and REAL
        df['label'] = df['label'].astype(str).str.strip().str.upper()
        df = df[df['label'].isin(['FAKE', 'REAL'])]
        
        if len(df) == 0:
            print("\n⚠ No valid FAKE/REAL labels found in dataset")
            print("Please check your label column format")
            return None
        
        print(f"\n✓ After removing missing values: {df.shape[0]} rows")
        print(f"✓ Label distribution:\n{df['label'].value_counts()}")
        
        return df
    
    except FileNotFoundError:
        print(f"\n✗ File not found: {file_path}")
        return None
    except Exception as e:
        print(f"\n✗ Error loading dataset: {str(e)}")
        return None

def create_sample_dataset():
    """Create a sample dataset for demonstration"""
    sample_data = {
        'text': [
            "Scientists discover new treatment for cancer that shows promising results in clinical trials",
            "BREAKING: Aliens land in New York City, government covers it up with fake news!!!",
            "Stock market reaches new high amid economic recovery and investor confidence",
            "You won't believe what this celebrity did! Doctors hate this one weird trick!",
            "Research shows climate change affects global temperatures and weather patterns",
            "SHOCKING: The earth is flat and governments are hiding the truth from citizens!",
            "New technology improves renewable energy efficiency by significant margin",
            "Miracle cure discovered! Lose 50 pounds in one week without exercise or diet!",
            "Education reform bill passes in parliament after long debate and discussion",
            "Secret society controls all world governments, insider reveals shocking details!",
            "Local community raises funds for new hospital wing construction project",
            "UNBELIEVABLE: Drink this juice to cure all diseases instantly!!!",
            "Economic indicators suggest steady growth in manufacturing sector this quarter",
            "Bill Gates wants to microchip everyone through vaccines, whistleblower says",
            "University researchers publish findings on artificial intelligence applications",
            "This ONE simple trick will make you rich overnight guaranteed 100%!!!",
        ],
        'label': ['REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 
                 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE']
    }
    
    # Create larger sample by repeating
    df = pd.DataFrame(sample_data)
    df = pd.concat([df] * 100, ignore_index=True)
    
    print("✓ Sample dataset created for demonstration")
    print(f"✓ Total samples: {len(df)}")
    return df

# ==================== MODEL BUILDING ====================
def build_model(vocab_size, embedding_dim, max_len):
    """Build LSTM-based deep learning model"""
    print("\n[4] Building Deep Learning Model...")
    
    model = Sequential([
        # Embedding Layer
        Embedding(input_dim=vocab_size, 
                 output_dim=embedding_dim, 
                 input_length=max_len,
                 name='embedding_layer'),
        
        # Bidirectional LSTM Layer
        Bidirectional(LSTM(64, return_sequences=True), name='bi_lstm_1'),
        Dropout(0.5),
        
        # Second LSTM Layer
        Bidirectional(LSTM(32), name='bi_lstm_2'),
        Dropout(0.5),
        
        # Dense Layers
        Dense(64, activation='relu', name='dense_1'),
        Dropout(0.5),
        
        Dense(32, activation='relu', name='dense_2'),
        Dropout(0.3),
        
        # Output Layer (Binary Classification)
        Dense(1, activation='sigmoid', name='output')
    ])
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    print("✓ Model architecture created")
    print("\nModel Summary:")
    model.summary()
    
    return model

# ==================== TRAINING ====================
def train_model(model, X_train, y_train, X_test, y_test):
    """Train the model with callbacks"""
    print("\n[5] Training Model...")
    print("This may take a few minutes depending on your system...")
    
    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    checkpoint = ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True)
    
    # Train
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    
    print("\n✓ Training completed!")
    return history

# ==================== EVALUATION ====================
def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    print("\n[6] Evaluating Model...")
    
    # Predictions
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n" + "=" * 50)
    print("MODEL PERFORMANCE METRICS")
    print("=" * 50)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("=" * 50)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['REAL', 'FAKE']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"True Negatives (REAL):  {cm[0][0]}")
    print(f"False Positives (FAKE): {cm[0][1]}")
    print(f"False Negatives (REAL): {cm[1][0]}")
    print(f"True Positives (FAKE):  {cm[1][1]}")
    
    return accuracy, precision, recall, f1

# ==================== MAIN EXECUTION ====================
def main():
    # Ask user for dataset path
    print("\n[Dataset Loading]")
    print("Please provide the path to your dataset CSV file.")
    print("The CSV should have 'text' and 'label' columns.")
    print("Labels should be 'FAKE' or 'REAL'")
    print("\nPress Enter to use sample dataset for demonstration")
    
    file_path = input("\nEnter dataset path: ").strip().strip('"').strip("'")
    
    if not file_path:
        df = create_sample_dataset()
    else:
        df = load_and_prepare_data(file_path)
    
    if df is None:
        print("\n✗ Cannot proceed without valid dataset. Exiting...")
        return
    
    # Preprocessing
    print("\n[2] Preprocessing Text Data...")
    df['processed_text'] = df['text'].apply(preprocess_text)
    print("✓ Text preprocessing completed")
    
    # Convert labels to binary
    print("\n✓ Unique labels in dataset:", df['label'].unique())
    label_mapping = {'REAL': 0, 'FAKE': 1}
    df['label_binary'] = df['label'].map(label_mapping)
    
    # Double check for any NaN in label_binary
    if df['label_binary'].isna().any():
        print("\n⚠ Warning: Some labels couldn't be mapped. Removing them...")
        df = df.dropna(subset=['label_binary'])
        print(f"✓ Remaining samples: {len(df)}")
    
    # Prepare data
    X = df['processed_text'].values
    y = df['label_binary'].values
    
    print("\n[3] Creating Word Embeddings...")
    
    # Tokenization
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
    tokenizer.fit_on_texts(X)
    
    # Convert to sequences
    sequences = tokenizer.texts_to_sequences(X)
    X_padded = pad_sequences(sequences, maxlen=MAX_LEN, padding='post')
    
    print(f"✓ Vocabulary size: {len(tokenizer.word_index) + 1}")
    print(f"✓ Sequences created with max length: {MAX_LEN}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_padded, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"✓ Training set: {len(X_train)} samples")
    print(f"✓ Testing set: {len(X_test)} samples")
    
    # Build model
    model = build_model(MAX_WORDS, EMBEDDING_DIM, MAX_LEN)
    
    # Train model
    history = train_model(model, X_train, y_train, X_test, y_test)
    
    # Evaluate model
    evaluate_model(model, X_test, y_test)
    
    # Save model and tokenizer
    print("\n[7] Saving Model and Tokenizer...")
    model.save('fake_news_model.h5')
    
    # Save tokenizer
    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    
    # Save configuration
    config = {
        'max_len': MAX_LEN,
        'max_words': MAX_WORDS,
        'embedding_dim': EMBEDDING_DIM
    }
    with open('model_config.pkl', 'wb') as f:
        pickle.dump(config, f)
    
    print("✓ Model saved as 'fake_news_model.h5'")
    print("✓ Tokenizer saved as 'tokenizer.pkl'")
    print("✓ Configuration saved as 'model_config.pkl'")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print("\nYou can now use 'predict.py' to make predictions on new articles")
    print("without retraining the model!")
    print("=" * 70)

if __name__ == "__main__":
    main()