import json
import random
import pickle
import os

from flask import Flask, render_template, request, jsonify

# NLP Libraries
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC # Support Vector Classifier for intent classification

# Initialize Flask app
app = Flask(__name__)

# Initialize NLTK Stemmer
stemmer = PorterStemmer()

# --- Global variables for the model and vectorizer ---
# These will be loaded or trained once when the app starts
model = None
vectorizer = None
intents_data = None
words = []
classes = []
documents = []

# --- File paths for saving/loading the model and vectorizer ---
MODEL_PATH = 'chat_model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'
INTENTS_FILE = 'intents.json'

def load_intents():
    """Loads the intents data from the JSON file."""
    global intents_data
    with open(INTENTS_FILE, 'r', encoding='utf-8') as file:
        intents_data = json.load(file)
    print(f"Loaded {len(intents_data['intents'])} intents from {INTENTS_FILE}")

def preprocess_text(sentence):
    """
    Tokenizes and stems a sentence.
    Args:
        sentence (str): The input text.
    Returns:
        list: A list of stemmed tokens.
    """
    tokens = word_tokenize(sentence.lower()) # Tokenize and convert to lowercase
    stemmed_tokens = [stemmer.stem(token) for token in tokens if token.isalnum()] # Stem and remove non-alphanumeric
    return stemmed_tokens

def train_model():
    """
    Trains the chatbot model if it hasn't been trained already or if files don't exist.
    Saves the trained model and vectorizer to disk.
    """
    global model, vectorizer, words, classes, documents, intents_data

    # Load intents if not already loaded
    if intents_data is None:
        load_intents()

    # If model and vectorizer already loaded/exist, skip training
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        print("Loading pre-trained model and vectorizer...")
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        print("Model and vectorizer loaded.")
        return

    print("Training new model...")

    # Prepare training data
    training_sentences = []
    training_tags = []

    for intent in intents_data['intents']:
        tag = intent['tag']
        classes.append(tag) # Store all unique tags (intents)
        for pattern in intent['patterns']:
            # For each pattern, preprocess it and add to training data
            stemmed_pattern = " ".join(preprocess_text(pattern))
            training_sentences.append(stemmed_pattern)
            training_tags.append(tag)

    # Create TF-IDF Vectorizer
    # Converts text data into numerical feature vectors
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X_train = vectorizer.fit_transform(training_sentences)

    # Train a Linear Support Vector Classifier model
    # This model will learn to map vectorized sentences to their corresponding intent tags
    model = LinearSVC(max_iter=5000) # Increased max_iter for convergence
    model.fit(X_train, training_tags)

    # Save the trained model and vectorizer
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)

    print("Model training complete and saved.")

def get_response(user_message):
    """
    Predicts the intent of the user's message and returns a random response
    from the corresponding intent.
    Args:
        user_message (str): The raw user input message.
    Returns:
        str: A randomly selected response from the predicted intent.
    """
    if not user_message.strip(): # Handle empty messages
        return "Please say something."

    # Preprocess the user message
    processed_message = " ".join(preprocess_text(user_message))

    # Transform the processed message using the trained vectorizer
    # The [processed_message] ensures it's treated as a list of one document
    message_vector = vectorizer.transform([processed_message])

    # Predict probabilities for each intent
    # Note: LinearSVC's `decision_function` can be used to get scores,
    # but for simple classification, `predict` directly gives the class.
    # If you need probabilities, RandomForestClassifier or LogisticRegression might be better.
    # For this simple bot, we'll just get the predicted class.
    predicted_tag = model.predict(message_vector)[0]

    # Get the confidence score (distance to hyperplane for LinearSVC)
    # We take the absolute value of the decision function score for the predicted class
    # to use it as a 'confidence' proxy. Higher absolute value means more confident.
    # For a simple bot, a fixed threshold might suffice, or we can just pick the top tag.
    decision_scores = model.decision_function(message_vector)[0]
    confidence = abs(decision_scores[model.classes_.tolist().index(predicted_tag)])


    print(f"User message: '{user_message}' -> Processed: '{processed_message}'")
    print(f"Predicted Tag: '{predicted_tag}', Confidence: {confidence:.2f}")

    # Set a confidence threshold
    # If confidence is below this, consider it an unknown intent
    CONFIDENCE_THRESHOLD = 0.5 # You might need to adjust this based on your data and model

    if confidence < CONFIDENCE_THRESHOLD:
        return "I'm not sure I understand that. Can you rephrase?"


    # Find the intent in our intents_data
    for intent in intents_data['intents']:
        if intent['tag'] == predicted_tag:
            return random.choice(intent['responses']) # Return a random response from the matched intent

    # Fallback if somehow no intent is matched (shouldn't happen with predict())
    return "I'm sorry, I don't know how to respond to that."


# --- Flask Routes ---

@app.route("/")
def home():
    """Renders the main chatbot HTML page."""
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    """
    API endpoint to handle chat messages.
    Receives user input, gets chatbot response, and returns as JSON.
    """
    user_message = request.json.get("message") # Get message from POST request
    response = get_response(user_message)      # Get bot's response
    return jsonify({"response": response})     # Return response as JSON

# --- Main execution block ---
if __name__ == "__main__":
    # Ensure NLTK data is downloaded (run once before starting app)
    try:
        word_tokenize("test")
    except LookupError:
        import nltk
        nltk.download('punkt')
        # nltk.download('wordnet') # Optional for lemmatization
        # nltk.download('omw-1.4') # Required for wordnet

    load_intents()  # Load the intents data
    train_model()   # Train or load the model

    # Run the Flask development server
    # In a production environment, use a production-ready WSGI server like Gunicorn or uWSGI
    app.run(debug=True) # debug=True enables auto-reloading and helpful error messages