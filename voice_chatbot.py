import streamlit as st
import nltk
import string
import speech_recognition as sr
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize

# --- 1. NLTK Setup ---
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('punkt_tab')

# --- 2. Helper: Create Sample Data ---
def create_sample_file():
    """Creates a sample text file if one doesn't exist."""
    if not os.path.exists("topic.txt"):
        text = """
        Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by animals including humans.
        AI research has been defined as the field of study of intelligent agents, which refers to any system that perceives its environment and takes actions that maximize its chance of achieving its goals.
        The term "artificial intelligence" had previously been used to describe machines that mimic and display "human" cognitive skills that are associated with the human mind, such as "learning" and "problem-solving".
        Machine learning is a subset of AI that focuses on building systems that learn (or improve performance) based on data they consume.
        Deep learning is a subset of machine learning that uses multi-layered neural networks.
        """
        with open("topic.txt", "w", encoding='utf-8') as f:
            f.write(text.strip())

# --- 3. Preprocessing & Chatbot Logic ---

def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = f.read().replace('\n', ' ')
    return sent_tokenize(data)

def preprocess(text):
    """Cleans text for the vectorizer."""
    text = text.lower()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    clean_tokens = [w for w in tokens if w not in string.punctuation and w not in stop_words]
    return " ".join(clean_tokens)

def get_response(query, sentences):
    """
    Core Chatbot Logic:
    1. Vectorize sentences + query.
    2. Calculate Cosine Similarity.
    3. Return best match.
    """
    sentences_with_query = sentences + [query]
    vectorizer = TfidfVectorizer(preprocessor=preprocess)
    tfidf_matrix = vectorizer.fit_transform(sentences_with_query)
    
    # Compare query (last vector) with all sentences (previous vectors)
    cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    
    # Find best match
    best_match_index = cosine_sim.argsort()[0][-1]
    similarity_score = cosine_sim[0][best_match_index]
    
    if similarity_score < 0.2:
        return "I'm sorry, I don't have enough information about that in my text file."
    else:
        return sentences[best_match_index]

# --- 4. Speech Recognition Logic ---

def transcribe_speech():
    """
    Listens to the microphone and returns the transcribed text.
    Returns: (text, error_message)
    """
    r = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("Listening... Speak now.")
            # Adjust for background noise
            r.adjust_for_ambient_noise(source)
            # Listen
            audio = r.listen(source, timeout=5)
            st.info("Processing...")
            # Transcribe
            text = r.recognize_google(audio)
            return text, None
            
    except sr.RequestError:
        return None, "API unavailable."
    except sr.UnknownValueError:
        return None, "Unable to recognize speech."
    except Exception as e:
        return None, f"Error: {e}"

# --- 5. Streamlit App Interface ---

def main():
    st.set_page_config(page_title="Voice Chatbot", page_icon="🗣️")
    st.title("🗣️ Speech-Enabled Chatbot")
    
    # Ensure data exists
    create_sample_file()
    
    # Load Knowledge Base
    try:
        sentences = load_data("topic.txt")
    except FileNotFoundError:
        st.error("topic.txt not found.")
        return

    st.write("Ask a question about **Artificial Intelligence** using Text OR Voice.")

    # Initialize session state to hold the chat history or last query
    if 'user_input' not in st.session_state:
        st.session_state['user_input'] = ""
    if 'bot_response' not in st.session_state:
        st.session_state['bot_response'] = ""

    # --- UI Layout ---
    col1, col2 = st.columns([3, 1])

    # Method 1: Text Input
    with col1:
        text_input = st.text_input("Type your question:", key="text_field")

    # Method 2: Voice Input
    with col2:
        st.write("") # Spacer
        st.write("") # Spacer
        if st.button("🎤 Record"):
            voice_text, error = transcribe_speech()
            if voice_text:
                st.session_state['user_input'] = voice_text
                # If voice is successful, we trigger the bot response immediately
                st.session_state['bot_response'] = get_response(voice_text, sentences)
            elif error:
                st.error(error)

    # Handle Text Input Submission
    # If the user typed something and hit enter (text_input changes)
    if text_input and text_input != st.session_state.get('last_text_input', ''):
        st.session_state['user_input'] = text_input
        st.session_state['bot_response'] = get_response(text_input, sentences)
        st.session_state['last_text_input'] = text_input

    # --- Display Results ---
    if st.session_state['user_input']:
        st.divider()
        st.markdown(f"**You asked:** {st.session_state['user_input']}")
        st.success(f"**Chatbot answers:** {st.session_state['bot_response']}")

if __name__ == "__main__":
    main()