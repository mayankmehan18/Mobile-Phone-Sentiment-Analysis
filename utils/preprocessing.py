"""
Text preprocessing utilities for the mobile phone sentiment analysis system.
"""

import re
import nltk
import spacy
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize
import logging
import sys
import string
import random

# Import configuration
sys.path.append(".")
from mobile_phone_sentiment_analysis.config.config import NLTK_RESOURCES, SPACY_MODEL, TEXT_PREPROCESSING

# Initialize logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def initialize_nltk():
    """Download and initialize required NLTK resources."""
    for resource in NLTK_RESOURCES:
        try:
            nltk.download(resource, quiet=True)
            logger.info(f"Successfully downloaded NLTK resource: {resource}")
        except Exception as e:
            logger.error(f"Failed to download NLTK resource {resource}: {str(e)}")
            
def initialize_spacy():
    """Initialize SpaCy model."""
    try:
        nlp = spacy.load(SPACY_MODEL)
        logger.info(f"Successfully loaded SpaCy model: {SPACY_MODEL}")
        return nlp
    except Exception as e:
        logger.error(f"Failed to load SpaCy model {SPACY_MODEL}: {str(e)}")
        logger.info("Attempting to download the model...")
        try:
            spacy.cli.download(SPACY_MODEL)
            nlp = spacy.load(SPACY_MODEL)
            logger.info(f"Successfully downloaded and loaded SpaCy model: {SPACY_MODEL}")
            return nlp
        except Exception as e2:
            logger.error(f"Failed to download SpaCy model {SPACY_MODEL}: {str(e2)}")
            return None

def clean_text(text):
    """
    Basic text cleaning.
    
    Args:
        text (str): Input text to clean
        
    Returns:
        str: Cleaned text
    """
    if not isinstance(text, str):
        return ""
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    
    # Remove special characters and numbers (keep letters, spaces, and basic punctuation for sentence structure)
    text = re.sub(r'[^\w\s.,!?]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def get_synonyms(word):
    """Get synonyms for a word using WordNet."""
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonyms.add(lemma.name().replace('_', ' '))
    return list(synonyms)

def synonym_replacement(text, n=1):
    """Replace n words in the text with their synonyms."""
    words = text.split()
    if len(words) <= 1:
        return text
    
    # Only consider words with 3+ chars that aren't stopwords
    stop_words = set(stopwords.words('english'))
    candidate_words = [word for word in words if len(word) >= 3 and word not in stop_words]
    
    if not candidate_words:
        return text
    
    n = min(n, len(candidate_words))
    replace_indices = random.sample(range(len(candidate_words)), n)
    
    new_words = words.copy()
    for i in replace_indices:
        word = candidate_words[i]
        word_idx = words.index(word)
        
        synonyms = get_synonyms(word)
        if synonyms:
            new_words[word_idx] = random.choice(synonyms)
    
    return ' '.join(new_words)

def random_swap(text, n=1):
    """Randomly swap n pairs of words in the text."""
    words = text.split()
    if len(words) <= 1:
        return text
    
    n = min(n, len(words)//2)
    for _ in range(n):
        idx1, idx2 = random.sample(range(len(words)), 2)
        words[idx1], words[idx2] = words[idx2], words[idx1]
    
    return ' '.join(words)

def expand_contractions(text):
    """Expand contractions in text."""
    contractions = {
        "ain't": "is not", "aren't": "are not", "can't": "cannot", 
        "couldn't": "could not", "didn't": "did not", "doesn't": "does not",
        "don't": "do not", "hadn't": "had not", "hasn't": "has not",
        "haven't": "have not", "he'd": "he would", "he'll": "he will",
        "he's": "he is", "i'd": "i would", "i'll": "i will", "i'm": "i am",
        "i've": "i have", "isn't": "is not", "it's": "it is", "let's": "let us",
        "shouldn't": "should not", "that's": "that is", "there's": "there is",
        "they'd": "they would", "they'll": "they will", "they're": "they are",
        "they've": "they have", "wasn't": "was not", "we'd": "we would",
        "we're": "we are", "we've": "we have", "weren't": "were not",
        "what's": "what is", "where's": "where is", "who's": "who is",
        "won't": "will not", "wouldn't": "would not", "you'd": "you would",
        "you'll": "you will", "you're": "you are", "you've": "you have"
    }
    
    # Sort contractions by length (longest first) to avoid partial replacements
    sorted_contractions = sorted(contractions.items(), key=lambda x: len(x[0]), reverse=True)
    
    for contraction, expansion in sorted_contractions:
        text = text.replace(contraction, expansion)
    
    return text

def preprocess_text(text, use_spacy=False):
    """
    Preprocess text for sentiment analysis with enhanced support for social media content.
    
    Args:
        text (str): Input text
        use_spacy (bool): Whether to use spaCy for preprocessing
        
    Returns:
        str: Preprocessed text
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Handle social media specific patterns
    
    # Save emojis for later analysis - they carry sentiment information
    emoji_pattern = re.compile(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF\U00002702-\U000027B0\U000024C2-\U0001F251]+')
    emojis = emoji_pattern.findall(text)
    emoji_sentiments = {
        'positive': ['😊', '👍', '❤️', '🔥', '🙌', '😍', '🥰', '💯', '🙏', '👏', '✨', '🤩', '😁'],
        'negative': ['😡', '👎', '😠', '😤', '😞', '😥', '😭', '💔', '😒', '🙄', '😩', '😫']
    }
    
    # Extract hashtags and preserve them
    hashtag_pattern = re.compile(r'#(\w+)')
    hashtags = hashtag_pattern.findall(text)
    
    # Extract mentions and preserve if relevant
    mention_pattern = re.compile(r'@(\w+)')
    mentions = mention_pattern.findall(text)
    
    # Standardize common YouTube abbreviations and slang
    youtube_slang = {
        'phn': 'phone',
        'fone': 'phone',
        'gr8': 'great',
        'plz': 'please',
        'pls': 'please',
        'u': 'you',
        'ur': 'your',
        'yt': 'youtube',
        'vid': 'video',
        'vids': 'videos',
        'rn': 'right now',
        'fav': 'favorite',
        'favs': 'favorites',
        'def': 'definitely',
        'legit': 'legitimate',
        'sux': 'sucks',
        'suxx': 'sucks',
        'thx': 'thanks',
        'tx': 'thanks',
        'ty': 'thank you',
        'btw': 'by the way',
        'idk': 'i don\'t know',
        'imo': 'in my opinion',
        'imho': 'in my humble opinion',
        'tbh': 'to be honest',
        'af': 'as fuck',
        'tho': 'though',
        'lol': '',  # Often meaningless in sentiment context
        'lmao': '', # Often meaningless in sentiment context
        'omg': 'oh my god',
        'wtf': 'what the f',
        'wth': 'what the heck',
        'asap': 'as soon as possible',
        'irl': 'in real life',
        'fb': 'facebook',
        'ig': 'instagram',
        'dm': 'direct message',
        'pic': 'picture',
        'pics': 'pictures',
        'pic\'s': 'pictures',
        'pic`s': 'pictures',
        'pic"s': 'pictures',
        "pic's": 'pictures',
        'fam': 'family',
        'bro': 'brother',
        'bros': 'brothers',
        'sis': 'sister',
        'app': 'application'
    }
    
    # Clean text
    text = text.lower()  # Convert to lowercase
    
    # Replace YouTube slang with standard words
    words = text.split()
    for i, word in enumerate(words):
        if word in youtube_slang:
            words[i] = youtube_slang[word]
    
    text = ' '.join(words)
    
    # Replace contractions
    text = text.replace("won't", "will not")
    text = text.replace("can't", "cannot")
    text = text.replace("n't", " not")
    text = text.replace("'re", " are")
    text = text.replace("'s", " is")
    text = text.replace("'d", " would")
    text = text.replace("'ll", " will")
    text = text.replace("'ve", " have")
    text = text.replace("'m", " am")
    
    # Handle special YouTube patterns
    text = re.sub(r'(\d+)k\s', r'\1000 ', text)  # Convert 10k to 10000
    text = re.sub(r'(\d+)m\s', r'\1000000 ', text)  # Convert 1m to 1000000
    
    # Remove URLs, they don't carry sentiment
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Replace numbers with placeholder if not part of product names
    text = re.sub(r'(?<!\w)(\d+)(?!\w)', ' NUM ', text)
    
    # Preserve product names by keeping specific patterns
    product_patterns = [
        r's\d+', r'galaxy s\d+', r'iphone \d+', r'note \d+', r'pixel \d+',
        r'oneplus \d+', r'pro max', r'ultra', r'fold\d*', r'flip\d*', r'plus'
    ]
    
    for pattern in product_patterns:
        matches = re.finditer(pattern, text)
        for match in matches:
            product_name = match.group(0)
            normalized = product_name.replace(' ', '_')
            text = text.replace(product_name, normalized)
    
    # Remove punctuation except in specific cases
    punctuation_to_remove = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
    for char in punctuation_to_remove:
        text = text.replace(char, ' ')
    
    # Normalize whitespace again
    text = re.sub(r'\s+', ' ', text)
    
    # Get back relevant hastags as features
    phone_related_hashtags = ['samsung', 'iphone', 'pixel', 'android', 'ios', 
                              'smartphone', 'mobile', 'phone', 'galaxy', 'batterylife',
                              'camera', 'tech', 'gadget', 'review', 's25', 'battery']
    
    for hashtag in hashtags:
        hashtag_lower = hashtag.lower()
        if any(term in hashtag_lower for term in phone_related_hashtags):
            # Add back important hashtags but remove the # symbol
            text += f" {hashtag_lower}"
    
    # Add back sentiment-carrying emojis as text features
    positive_emoji_count = sum(1 for emoji in emojis if emoji in emoji_sentiments['positive'])
    negative_emoji_count = sum(1 for emoji in emojis if emoji in emoji_sentiments['negative'])
    
    if positive_emoji_count > 0 and negative_emoji_count == 0:
        text += " positive_emoji"
        if positive_emoji_count >= 3:
            text += " very_positive_emoji multiple_positive_emoji"
    elif negative_emoji_count > 0 and positive_emoji_count == 0:
        text += " negative_emoji"
        if negative_emoji_count >= 3:
            text += " very_negative_emoji multiple_negative_emoji"
    elif positive_emoji_count > 0 and negative_emoji_count > 0:
        text += " mixed_emoji"
    
    # Add special tokens for battery emoji
    if '🔋' in emojis:
        text += " battery_emoji"
    
    # Add special tokens for camera emoji
    if '📸' in emojis or '📷' in emojis or '📱' in emojis:
        text += " camera_emoji"
        
    # Add special tokens for screen/display emoji
    if '📱' in emojis or '💻' in emojis:
        text += " screen_emoji"
    
    # Add special tokens for money/price emoji
    if '💰' in emojis or '💲' in emojis or '💵' in emojis or '💸' in emojis:
        text += " price_emoji"
    
    # Process with spaCy if requested (lemmatization, etc.)
    if use_spacy and nlp is not None:
        try:
            doc = nlp(text)
            # Keep only lemmatized tokens that are alphabetic and not stopwords
            tokens = [token.lemma_ for token in doc 
                      if token.is_alpha and not token.is_stop and len(token) > 1]
            text = ' '.join(tokens)
        except Exception as e:
            logger.error(f"SpaCy preprocessing error: {str(e)}")
    
    # Final cleanup
    text = text.strip()
    
    # Restore product name formatting
    for pattern in product_patterns:
        normalized_pattern = pattern.replace(' ', '_')
        matches = re.finditer(normalized_pattern, text)
        for match in matches:
            normalized = match.group(0)
            original = normalized.replace('_', ' ')
            text = text.replace(normalized, original)
    
    return text

def preprocess_with_spacy(text, nlp=None):
    """
    Preprocess text using spaCy for advanced NLP features.
    
    Args:
        text (str): Input text
        nlp: spaCy NLP object
        
    Returns:
        str: Preprocessed text
    """
    import spacy
    
    # Basic preprocessing first
    text = preprocess_text(text, advanced=False)
    
    # Load spaCy if not provided
    if nlp is None:
        try:
            nlp = spacy.load("en_core_web_sm")
        except Exception as e:
            logger.error(f"Error loading spaCy model: {str(e)}")
            # Fallback to basic preprocessing
            return preprocess_text(text, advanced=True)
    
    # Process text with spaCy
    doc = nlp(text)
    
    # Filter tokens
    tokens = []
    for token in doc:
        # Skip stopwords, punctuation, and short words
        if token.is_stop or token.is_punct or len(token.text) < 2:
            continue
        
        # Use lemma
        tokens.append(token.lemma_)
    
    # Join tokens
    processed_text = " ".join(tokens)
    
    return processed_text

def extract_parts_of_speech(doc):
    """
    Extract parts of speech from a SpaCy document.
    
    Args:
        doc: SpaCy Doc object
        
    Returns:
        dict: Dictionary of POS-tagged tokens
    """
    if doc is None:
        return {}
    
    pos_dict = {
        'nouns': [token.text for token in doc if token.pos_ == 'NOUN'],
        'verbs': [token.text for token in doc if token.pos_ == 'VERB'],
        'adjectives': [token.text for token in doc if token.pos_ == 'ADJ'],
        'adverbs': [token.text for token in doc if token.pos_ == 'ADV']
    }
    
    return pos_dict

def extract_named_entities(doc):
    """
    Extract named entities from a SpaCy document.
    
    Args:
        doc: SpaCy Doc object
        
    Returns:
        dict: Dictionary of named entities by type
    """
    if doc is None:
        return {}
    
    entities = {}
    for ent in doc.ents:
        if ent.label_ not in entities:
            entities[ent.label_] = []
        entities[ent.label_].append(ent.text)
    
    return entities

# Initialize NLTK and SpaCy when module is imported
initialize_nltk()
nlp = initialize_spacy()
