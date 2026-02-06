"""
Main sentiment analyzer for the mobile phone sentiment analysis system.
"""

import sys
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, cross_val_score
import joblib
import logging
import nltk
import random
from sklearn.base import BaseEstimator, TransformerMixin
import re

# Import configuration and utilities
sys.path.append(".")
from mobile_phone_sentiment_analysis.config.config import MODEL_SAVE_DIR, MAX_FEATURES, N_ESTIMATORS, RANDOM_STATE, C_VALUE, MAX_ITER, CLASS_WEIGHT
from mobile_phone_sentiment_analysis.config.config import POSITIVE_WORDS, NEGATIVE_WORDS, NEUTRAL_WORDS, INTENSIFIERS, NEGATORS
from mobile_phone_sentiment_analysis.config.config import DATA_AUGMENTATION, ENSEMBLE_WEIGHTS, CROSS_VALIDATION_FOLDS
from mobile_phone_sentiment_analysis.utils.preprocessing import preprocess_text, preprocess_with_spacy, nlp
from mobile_phone_sentiment_analysis.utils.preprocessing import synonym_replacement, random_swap
from mobile_phone_sentiment_analysis.utils.feature_extraction import (
    extract_aspects, rule_based_sentiment, aspect_based_sentiment, get_aspect_context
)
from mobile_phone_sentiment_analysis.models.aspect_models import AspectModelManager

# Initialize logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def augment_data(texts, labels, multiplier=1):
    """Augment training data using NLP techniques."""
    if not DATA_AUGMENTATION.get('enabled', False):
        return texts, labels
    
    logger.info(f"Augmenting training data with multiplier {multiplier}...")
    
    # Convert pandas Series to list if necessary
    texts_list = texts.tolist() if hasattr(texts, 'tolist') else list(texts)
    labels_list = labels.tolist() if hasattr(labels, 'tolist') else list(labels)
    
    augmented_texts = texts_list.copy()
    augmented_labels = labels_list.copy()
    
    # Only augment texts that are longer than 10 words
    eligible_indices = [i for i, text in enumerate(texts_list) if len(str(text).split()) > 10]
    
    if not eligible_indices:
        logger.warning("No eligible texts found for augmentation")
        return texts, labels
    
    # Randomly select indices for augmentation based on multiplier
    num_to_augment = int(min(len(eligible_indices), len(texts_list) * multiplier))
    if num_to_augment <= 0:
        return texts, labels
        
    indices_to_augment = random.sample(eligible_indices, num_to_augment)
    
    for idx in indices_to_augment:
        text = texts_list[idx]
        label = labels_list[idx]
        
        # Apply synonym replacement
        if DATA_AUGMENTATION.get('synonym_replacement', True):
            try:
                aug_text = synonym_replacement(str(text), n=2)
                augmented_texts.append(aug_text)
                augmented_labels.append(label)
            except Exception as e:
                logger.warning(f"Error in synonym replacement: {str(e)}")
        
        # Apply random swap
        if DATA_AUGMENTATION.get('random_swap', True):
            try:
                aug_text = random_swap(str(text), n=2)
                augmented_texts.append(aug_text)
                augmented_labels.append(label)
            except Exception as e:
                logger.warning(f"Error in random swap: {str(e)}")
    
    logger.info(f"Data augmentation complete. Original size: {len(texts_list)}, Augmented size: {len(augmented_texts)}")
    return augmented_texts, augmented_labels

# Custom feature extractors for sentiment analysis
class TextLengthExtractor(BaseEstimator, TransformerMixin):
    """Extract text length features"""
    def fit(self, x, y=None):
        return self
    
    def transform(self, texts):
        return np.array([[
            len(text),  # Total length
            len(text.split()),  # Word count
            sum(c == '!' for c in text),  # Exclamation count
            sum(c == '?' for c in text),  # Question mark count
            len(text) / max(len(text.split()), 1),  # Average word length
            sum(c.isupper() for c in text) / max(len(text), 1),  # Proportion of uppercase chars
            text.count('.') + text.count('...'),  # Period count
        ] for text in texts])

class SentimentLexiconFeatures(BaseEstimator, TransformerMixin):
    """Extract features based on sentiment lexicons"""
    def fit(self, x, y=None):
        return self
    
    def transform(self, texts):
        features = []
        for text in texts:
            text = text.lower()
            words = text.split()
            
            # Count sentiment words
            pos_count = sum(1 for word in words if word in POSITIVE_WORDS)
            neg_count = sum(1 for word in words if word in NEGATIVE_WORDS)
            neutral_count = sum(1 for word in words if word in NEUTRAL_WORDS)
            
            # Count intensifiers and negators
            intensifier_count = sum(1 for word in words if word in INTENSIFIERS)
            negator_count = sum(1 for word in words if word in NEGATORS)
            
            # Add YouTube-specific intensifiers common in comments
            youtube_intensifiers = ['af', 'asf', 'hella', 'mad', 'dummy', 'crazy', 'fr', 'frfr', 'deadass', 'no cap']
            youtube_intensifier_count = sum(1 for word in words if word in youtube_intensifiers)
            
            # Add social media specific sentiment indicators
            social_media_positive = ['goated', 'slaps', 'fire', 'lit', 'W', 'dub', 'clutch', 'bussin', 'clean']
            social_media_negative = ['L', 'mid', 'trash', 'dead', 'cap', 'flop', 'yikes', 'oof', 'skibidi']
            
            sm_pos_count = sum(1 for word in words if word in social_media_positive)
            sm_neg_count = sum(1 for word in words if word in social_media_negative)
            
            # Check for negated positive and negative words
            negation_window = 3
            negated_pos = 0
            negated_neg = 0
            
            for i, word in enumerate(words):
                if word in NEGATORS:
                    # Check the next few words for sentiment words
                    window_end = min(i + negation_window + 1, len(words))
                    for j in range(i+1, window_end):
                        if words[j] in POSITIVE_WORDS:
                            negated_pos += 1
                        elif words[j] in NEGATIVE_WORDS:
                            negated_neg += 1
            
            # Calculate ratios if there are words
            word_count = len(words) if words else 1
            pos_ratio = pos_count / word_count
            neg_ratio = neg_count / word_count
            neutral_ratio = neutral_count / word_count
            
            # Social media sentiment score
            sm_sentiment_score = (sm_pos_count - sm_neg_count) / max(1, sm_pos_count + sm_neg_count)
            
            # Sentiment score with negation handling
            effective_pos = pos_count - negated_pos + sm_pos_count  # Include social media positives
            effective_neg = neg_count - negated_neg + negated_pos + sm_neg_count  # Include social media negatives
            sentiment_score = (effective_pos - effective_neg) / word_count
            
            # Emoji sentiment feature
            emoji_pattern = re.compile(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF\U00002702-\U000027B0\U000024C2-\U0001F251]+')
            emojis = emoji_pattern.findall(text)
            emoji_count = len(emojis)
            
            # Positive/negative emoji detection
            positive_emojis = ['😊', '👍', '❤️', '🔥', '🙌', '😍', '🥰', '💯', '🙏', '👏', '✨', '🤩', '😁', '💪', '🤑', '⭐', '🌟', '💓', '👌', '😎', '💕', '💖', '🫶', '✅']
            negative_emojis = ['😡', '👎', '😠', '😤', '😞', '😥', '😭', '💔', '😒', '🙄', '😩', '😫', '😖', '😣', '😢', '😓', '😔', '🙁', '☹️', '💩', '😕', '😑', '🤡', '💀']
            
            pos_emoji_count = sum(text.count(emoji) for emoji in positive_emojis)
            neg_emoji_count = sum(text.count(emoji) for emoji in negative_emojis)
            
            emoji_sentiment = (pos_emoji_count - neg_emoji_count) / max(1, emoji_count) if emoji_count > 0 else 0
            
            features.append([
                pos_count,
                neg_count,
                neutral_count,
                pos_count - neg_count,  # Raw sentiment difference
                sentiment_score,  # Negation-aware sentiment score
                pos_ratio,
                neg_ratio,
                neutral_ratio,
                intensifier_count / word_count,  # Intensifier ratio
                negator_count / word_count,  # Negator ratio
                negated_pos / max(pos_count, 1),  # Proportion of positives that are negated
                negated_neg / max(neg_count, 1),  # Proportion of negatives that are negated
                1 if pos_count > neg_count else (-1 if neg_count > pos_count else 0),  # Simple polarity
                youtube_intensifier_count / word_count,  # YouTube intensifier ratio
                sm_pos_count / word_count,  # Social media positive ratio
                sm_neg_count / word_count,  # Social media negative ratio
                sm_sentiment_score,  # Social media sentiment score
                emoji_count / max(len(text), 1),  # Emoji density
                emoji_sentiment  # Emoji sentiment
            ])
        
        return np.array(features)

class ContextualPatternFeatures(BaseEstimator, TransformerMixin):
    """Extract contextual patterns like "but", "however" that may signal sentiment shifts"""
    def fit(self, x, y=None):
        return self
    
    def transform(self, texts):
        # Phrases that may indicate sentiment shift
        contrast_phrases = ['but', 'however', 'although', 'though', 'nonetheless', 
                          'nevertheless', 'yet', 'still', 'while', 'despite', 'in spite of']
        
        features = []
        for text in texts:
            text_lower = text.lower()
            words = text_lower.split()
            
            # Check for contrast phrases
            contrast_count = sum(1 for phrase in contrast_phrases if phrase in words)
            
            # Check for sentiment shifts around contrast phrases
            sentiment_shifts = 0
            for i, word in enumerate(words):
                if word in contrast_phrases:
                    # Analyze sentiment before and after the contrast phrase
                    pre_words = words[:i]
                    post_words = words[i+1:]
                    
                    pre_pos = sum(1 for w in pre_words if w in POSITIVE_WORDS)
                    pre_neg = sum(1 for w in pre_words if w in NEGATIVE_WORDS)
                    post_pos = sum(1 for w in post_words if w in POSITIVE_WORDS)
                    post_neg = sum(1 for w in post_words if w in NEGATIVE_WORDS)
                    
                    pre_sentiment = 1 if pre_pos > pre_neg else (-1 if pre_neg > pre_pos else 0)
                    post_sentiment = 1 if post_pos > post_neg else (-1 if post_neg > post_pos else 0)
                    
                    if pre_sentiment != post_sentiment and pre_sentiment != 0 and post_sentiment != 0:
                        sentiment_shifts += 1
            
            # Features for conditional phrases
            conditional_phrases = ['if', 'would', 'could', 'might', 'may']
            conditional_count = sum(1 for phrase in conditional_phrases if phrase in words)
            
            # Features for emphasis
            emphasis_patterns = ['!', 'really', 'very', 'absolutely', 'definitely', 'certainly']
            emphasis_count = sum(text_lower.count(pattern) for pattern in emphasis_patterns)
            
            features.append([
                contrast_count,
                sentiment_shifts,
                conditional_count,
                emphasis_count,
                contrast_count > 0,  # Binary feature for presence of contrast
                sentiment_shifts > 0,  # Binary feature for presence of sentiment shift
                conditional_count > 0,  # Binary feature for conditional language
            ])
        
        return np.array(features)

def ensure_model_dir():
    """Ensure the model save directory exists."""
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    logger.info(f"Ensuring model directory exists: {MODEL_SAVE_DIR}")

class SentimentAnalyzer:
    """
    Main sentiment analyzer class that combines ML and rule-based approaches.
    """
    
    def __init__(self):
        """Initialize the sentiment analyzer."""
        self.overall_model = None
        self.aspect_manager = AspectModelManager()
        self.trained = False
    
    def build_overall_model(self):
        """
        Build the overall sentiment model pipeline using an advanced text classification approach.
        """
        # Base SVM classifier
        base_svm = LinearSVC(
            C=C_VALUE,
            class_weight=CLASS_WEIGHT,
            dual=False,
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
            loss='squared_hinge'
        )
        
        # SVM with calibration to get probability estimates
        calibrated_svm = CalibratedClassifierCV(base_svm, cv=3, method='sigmoid')
        
        # Gradient Boosting classifier for ensemble
        gb_classifier = GradientBoostingClassifier(
            n_estimators=N_ESTIMATORS,
            learning_rate=0.1,
            max_depth=5,
            random_state=RANDOM_STATE
        )
        
        # Feature pipeline with multiple feature types
        feature_pipeline = FeatureUnion([
            ('tfidf', TfidfVectorizer(
                max_features=MAX_FEATURES,
                min_df=2,
                max_df=0.85,
                sublinear_tf=True,
                use_idf=True,
                ngram_range=(1, 3),
                norm='l2',
                stop_words='english'
            )),
            ('count_vec', CountVectorizer(
                max_features=int(MAX_FEATURES/2),
                ngram_range=(1, 2),
                binary=True,
                stop_words='english'
            )),
            ('text_stats', TextLengthExtractor()),
            ('lexicon_features', SentimentLexiconFeatures()),
            ('contextual_patterns', ContextualPatternFeatures())
        ])
        
        # Create voting ensemble for improved accuracy
        ensemble = VotingClassifier(
            estimators=[
                ('svm', calibrated_svm),
                ('gb', gb_classifier)
            ],
            voting='soft',
            weights=[0.7, 0.3]  # Weight SVM higher as it typically performs better for text
        )
        
        # Create pipeline with features and classifier
        self.overall_model = Pipeline([
            ('features', feature_pipeline),
            ('classifier', ensemble)
        ])
        
        logger.info("Built advanced ensemble sentiment model with SVM and Gradient Boosting")
    
    def train_overall_model(self, X_train, y_train):
        """
        Train the overall sentiment model.
        
        Args:
            X_train (array-like): Training text data
            y_train (array-like): Training sentiment labels
            
        Returns:
            self: The trained model instance
        """
        if self.overall_model is None:
            self.build_overall_model()
        
        # Augment training data
        X_train_aug, y_train_aug = augment_data(X_train, y_train, multiplier=0.3)
        
        # Preprocess the text data
        X_train_processed = [preprocess_text(text) for text in X_train_aug]
        
        # Cross-validation to evaluate model before final training
        if CROSS_VALIDATION_FOLDS > 1:
            logger.info(f"Performing {CROSS_VALIDATION_FOLDS}-fold cross-validation...")
            cv_scores = cross_val_score(
                self.overall_model, X_train_processed, y_train_aug, 
                cv=CROSS_VALIDATION_FOLDS, scoring='accuracy'
            )
            logger.info(f"Cross-validation accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        # Train the model on all training data
        logger.info(f"Training final overall sentiment model on {len(X_train_processed)} samples")
        self.overall_model.fit(X_train_processed, y_train_aug)
        self.trained = True
        
        return self
    
    def evaluate_overall_model(self, X_test, y_test):
        """
        Evaluate the overall sentiment model.
        
        Args:
            X_test (array-like): Test text data
            y_test (array-like): Test sentiment labels
            
        Returns:
            dict: Evaluation metrics
        """
        if not self.trained or self.overall_model is None:
            logger.error("Cannot evaluate overall model - not trained yet")
            return None
        
        # Preprocess the text data
        X_test_processed = [preprocess_text(text) for text in X_test]
        
        # Make predictions
        y_pred = self.overall_model.predict(X_test_processed)
        
        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        report = classification_report(y_test, y_pred, output_dict=True)
        
        logger.info(f"Evaluated overall sentiment model - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        logger.info(f"Precision: {precision:.4f}, Recall: {recall:.4f}")
        
        # Return metrics
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'precision': precision,
            'recall': recall,
            'classification_report': report
        }
    
    def train_aspect_models(self, aspect_datasets):
        """
        Train aspect-specific sentiment models.
        
        Args:
            aspect_datasets (dict): Dictionary mapping aspects to DataFrames
            
        Returns:
            dict: Evaluation metrics for each aspect model
        """
        return self.aspect_manager.train_aspect_models(aspect_datasets)
    
    def save_models(self):
        """
        Save all trained models to disk.
        
        Returns:
            bool: True if all models were saved successfully
        """
        ensure_model_dir()
        
        if not self.trained or self.overall_model is None:
            logger.error("Cannot save overall model - not trained yet")
            return False
        
        # Save overall model
        overall_model_path = os.path.join(MODEL_SAVE_DIR, "overall_sentiment_model.joblib")
        joblib.dump(self.overall_model, overall_model_path)
        logger.info(f"Saved overall sentiment model to {overall_model_path}")
        
        return True
    
    def load_models(self):
        """
        Load all models from disk.
        
        Returns:
            bool: True if all models were loaded successfully
        """
        # Load overall model
        overall_model_path = os.path.join(MODEL_SAVE_DIR, "overall_sentiment_model.joblib")
        
        try:
            self.overall_model = joblib.load(overall_model_path)
            self.trained = True
            logger.info(f"Loaded overall sentiment model from {overall_model_path}")
        except Exception as e:
            logger.error(f"Error loading overall model: {str(e)}")
            return False
        
        # Load aspect models
        aspect_success = self.aspect_manager.load_all_models()
        
        return aspect_success and self.trained
    
    def predict_overall_sentiment(self, text):
        """
        Predict overall sentiment for a text using the ML model.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Predicted sentiment
            float: Confidence score
        """
        if not self.trained or self.overall_model is None:
            logger.error("Cannot predict with overall model - not trained yet")
            return "neutral", 0.0
        
        # Preprocess the text
        processed_text = preprocess_text(text)
        
        # Make prediction
        prediction = self.overall_model.predict([processed_text])[0]
        
        # Get probability for the predicted class
        proba = self.overall_model.predict_proba([processed_text])[0]
        class_indices = self.overall_model.classes_
        sentiment_index = list(class_indices).index(prediction)
        confidence = proba[sentiment_index]
        
        return prediction, confidence
    
    def analyze_sentiment(self, text):
        """
        Analyze the sentiment of a text, including overall and aspect-specific sentiments.
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            dict: Analysis results with overall sentiment and aspect-specific sentiments
        """
        if not text or not isinstance(text, str):
            return {
                'overall_sentiment': 'neutral',
                'confidence': 0.5,
                'aspects': {}
            }
        
        # Extract aspects first
        aspects = extract_aspects(text)
        extracted_aspects = [aspect for aspect, detected in aspects.items() if detected]
        
        # Initialize the result dictionary
        result = {
            'overall_sentiment': 'neutral',
            'confidence': 0.5,
            'aspects': {}
        }
        
        text_lower = text.lower()
        
        # Handle YouTube comment metadata format
        # Format like: "@Username 2025-01-22 18:07\nNeutral  32321\nActual comment text..."
        youtube_metadata_match = re.search(r'^@[^\n]+\n(Positive|Negative|Neutral)\s+\d+\n', text)
        if youtube_metadata_match:
            # Extract the actual comment from the metadata
            comment_parts = text.split('\n', 2)
            if len(comment_parts) >= 3:
                # Use the actual comment text without the metadata
                text_lower = comment_parts[2].lower()
        
        # Enhanced YouTube-specific language patterns
        youtube_patterns = {
            # Trending positive language with updated 2024 slang 
            'positive': [
                r'looking to (switch|upgrade|buy)', r'(i\'m|im) sold', r'(can\'t|cant) wait',
                r'go(ing)? to (get|buy|purchase|pick)', r'(love|like) this (phone|device)',
                r'(worth|deserve) (the|every)', r'buying', r'(want|need) to (get|have)',
                r'(came|coming) from', r'(ordered|pre-?ordered)', r'(super|very) excited',
                r'just got (my|the)', r'(upgraded|switching) (to|from)', r'i have it', r'i own',
                r'i bought', r'(amazing|best|dope|cool|awesome) (stuff|thing)', r'tempted',
                # New 2024 trends
                r'(absolutely|actually) (fire|lit|goated)', r'(huge|big) (w|win|dub)',
                r'(a|the) (vibe|moment)', r'(chef kiss|chef\'s kiss)',
                r'take my money', r'(no|zero) complaints',
                r'(not even|ain\'t) (cappin|capping)', r'(for|fr) real',
                r'heat', r'hard', r'valid', r'clean (af|asf)', r'(hits|slaps) different',
                r'(unreal|insane)', r'peak', r'copped', r'cop (this|it)', r'devious',
                r'bussin', r'ate (and left no crumbs)?', r'based', r'(frfr|fr fr)'
            ],
            # Updated negative language with 2024 slang
            'negative': [
                r'never (buy|get)', r'waste of money', r'don\'t (even|ever)', r'not going to',
                r'not (worth|good|great)', r'skip (this|it)', r'terrible', r'avoid', r'regret',
                r'disappointed', r'stay away', r'problem', r'issue', r'trouble', r'defect',
                r'garbage', r'trash', r'junk', r'bad (phone|product|device|experience)',
                r'shouldn\'t (have|buy)', r'returning', r'returned',
                # New 2024 trends 
                r'(mid|basic|overhyped|overrated|over-?rated)', r'(not|no) (cap|kap)',
                r'(dead|died) (on|upon) arrival', r'fell off',
                r'fumbled (the|their)', r'(this|that)\'s crazy',
                r'L', r'(big|huge) L', r'(red flag|🚩)',
                r'tweakin', r'trippin', r'buggin', r'foul', r'hell nah',
                r'(pure|actual|literal) (garbage|trash|ass)', r'scam',
                r'rizz', r'flop', r'skibidi', r'ohio', r'not (it|that|him)',
                r'crazy (bad|terrible)', r'worst (.*) (ever|yet)'
            ],
            # Updated neutral language with 2024 patterns
            'neutral': [
                r'waiting for', r'reviews', r'instead of', r'compared to', r'vs\.?', r'thoughts on',
                r'(thinking|considered) (about|of)', r'any (issues|problems)', r'how is',
                r'how\'s', r'how (are|does)', r'(can|could) you', r'question', r'should i',
                r'better than', r'difference between', r'is it worth', r'recommend',
                # New 2024 trends
                r'hot take', r'unpopular opinion', r'ngl', r'tbh',
                r'am i (crazy|tripping|bugging|tweaking)', r'thoughts\?',
                r'on (god|g)', r'npc', r'rizz', r'ong', r'idk', r'lmk',
                r'wdyt', r'(not|n)gl', r'was curious', r'anyone else',
                r'noticed', r'hear me out', r'respectfully'
            ]
        }
        
        # Enhanced emoji detection with complete 2024 set
        emoji_sentiments = {
            'positive': [
                '😊', '👍', '❤️', '🔥', '🙌', '😍', '🥰', '💯', '🙏', '👏', '✨', '🤩', '😁',
                '💪', '🤑', '⭐', '🌟', '💓', '👌', '😎', '💕', '💖', '💙', '💚', '💛', '🧡',
                '🫶', '✅', '🤙', '💅', '🙃', '😘', '🔝', '💝', '🥳', '😇', '🤭', '🥹',
                '🤤', '👑', '🔆', '⚡', '🏆', '🙆', '💎', '💪'
            ],
            'negative': [
                '😡', '👎', '😠', '😤', '😞', '😥', '😭', '💔', '😒', '🙄', '😩', '😫', '😖',
                '😣', '😢', '😓', '😔', '🙁', '☹️', '💩', '😕', '😑', '😬', '🤕', '🤢', '🤮',
                '🥲', '🫠', '��‍💨', '🤡', '💀', '🤦', '🧢', '🚩', '👺', '🥴', '🧟', '🤨',
                '🙃', '🫤', '🪦', '👀', '😬', '😵‍💫', '😵', '🤧', '🤒'
            ],
            'neutral': [
                '🤔', '🧐', '🤷', '🤷‍♂️', '🤷‍♀️', '😐', '😶', '🙂', '😏', '😌', '🧠',
                '📱', '🔍', '🤓', '💭', '💬', '📝', '🗣️', '📲', '👁️', '👥'
            ]
        }
        
        # Check for current-generation phone models (2023-2024)
        current_gen_phones = [
            'iphone 15', 'iphone 16', 'iphone15', 'iphone16', 'iphone 15 pro', 'iphone 16 pro',
            'galaxy s24', 's24', 's24+', 's24 plus', 's24 ultra', 'galaxy s25', 's25', 's25+', 's25 ultra',
            'pixel 8', 'pixel 8 pro', 'pixel 9', 'pixel 9 pro', 'pixel fold', 'pixel 8a',
            'oneplus 12', 'oneplus 13', 'xiaomi 14', 'xiaomi 15', 
            'galaxy fold 6', 'fold6', 'z fold', 'z flip', 'flip6'
        ]
        
        is_current_gen = any(phone in text_lower for phone in current_gen_phones)
        
        # Check for social media language patterns typical to YouTube
        youtube_sentiment_score = 0
        
        # Stronger weightings for modern YouTube comment patterns
        youtube_pattern_weight = 0.3  # Increased from 0.2
        
        # Check for positive patterns
        positive_matches = sum(1 for pattern in youtube_patterns['positive'] if re.search(pattern, text_lower))
        youtube_sentiment_score += positive_matches * youtube_pattern_weight
        
        # Check for negative patterns
        negative_matches = sum(1 for pattern in youtube_patterns['negative'] if re.search(pattern, text_lower))
        youtube_sentiment_score -= negative_matches * youtube_pattern_weight
        
        # Enhanced emoji detection with more weight - emojis are critical in modern YouTube comments
        emoji_sentiment_score = 0
        emoji_weight = 0.35  # Increased from 0.25
        
        # Count positive emojis
        positive_emoji_count = sum(text.count(emoji) for emoji in emoji_sentiments['positive'])
        emoji_sentiment_score += positive_emoji_count * emoji_weight
        
        # Count negative emojis
        negative_emoji_count = sum(text.count(emoji) for emoji in emoji_sentiments['negative'])
        emoji_sentiment_score -= negative_emoji_count * emoji_weight
        
        # Very strong emoji indicators (multiple emojis of the same type)
        if positive_emoji_count >= 2 and negative_emoji_count == 0:
            result['overall_sentiment'] = 'positive'
            result['confidence'] = min(0.85, 0.7 + (positive_emoji_count * 0.05))
        elif negative_emoji_count >= 2 and positive_emoji_count == 0:
            result['overall_sentiment'] = 'negative'
            result['confidence'] = min(0.85, 0.7 + (negative_emoji_count * 0.05))
        elif positive_emoji_count > 0 and negative_emoji_count > 0:
            # Mixed emoji sentiment
            if positive_emoji_count > negative_emoji_count * 2:
                result['overall_sentiment'] = 'positive'
                result['confidence'] = 0.7
            elif negative_emoji_count > positive_emoji_count * 2:
                result['overall_sentiment'] = 'negative'
                result['confidence'] = 0.7
        
        # New: Check for trending social media "verdict" language (common in YouTube phone reviews)
        verdict_patterns = {
            'positive': [
                r'(cop|get) (this|it)( now)?', r'(don\'?t|do not) sleep on',
                r'must (buy|have|cop)', r'(total|absolute) (win|w)', r'(best|good) (purchase|buy)',
                r'(easy|no brainer) (choice|decision)', r'(absolutely )?worth (it|every penny)', 
                r'recommend (this|it)', r'lives up to the hype', r'(my|the) new daily driver',
                r'blown away', r'exceeded (my|all) expectations', r'(chef|chief)\'?s? kiss',
                r'(never|ain\'?t) (going|gonna) back', r'banger', r'top tier', r'elite'
            ],
            'negative': [
                r'(don\'?t|do not) (buy|get|waste)', r'(hard|easy) pass', r'just don\'?t',
                r'(not|ain\'?t)( even)? worth (it|the money)', r'disappointing', r'overhyped',
                r'(total|absolute) (l|loss|disappointment|letdown)', r'refund',
                r'returning (it|this)( immediately)?', r'not worth (your|the) (time|money)', 
                r'stay away', r'terrible (experience|purchase)', r'regret (buying|purchasing)',
                r'joke', r'skip (this|it)', r'(avoid|run) (at all costs)?', r'highway robbery'
            ],
            'neutral': [
                r'on the fence', r'mixed (feelings|opinions)', r'(wait|hold) for (reviews|sales)',
                r'depends on (your|what you)', r'(could|might) be worth it', r'not for everyone',
                r'(some|few) (issues|problems)', r'solid but', r'decent but', r'(wait for|get) (last year\'?s|previous) model',
                r'(wait for|until) (price|it) (drop|drops)', r'good (phone|device) but',
                r'(mixed|tough) (bag|call)', r'50/50', r'your mileage may vary', r'ymmv'
            ]
        }
        
        # Check for verdict patterns with high weight as they're often conclusive
        verdict_weight = 0.5
        for pattern in verdict_patterns['positive']:
            if re.search(pattern, text_lower):
                result['overall_sentiment'] = 'positive'
                result['confidence'] = 0.85
                break
            
        for pattern in verdict_patterns['negative']:
            if re.search(pattern, text_lower):
                result['overall_sentiment'] = 'negative'
                result['confidence'] = 0.85
                break
        
        for pattern in verdict_patterns['neutral']:
            if re.search(pattern, text_lower):
                result['overall_sentiment'] = 'neutral'
                result['confidence'] = 0.75
                break
        
        # Current model satisfaction check (more specific to detect expressions about keeping current phones)
        satisfaction_patterns = [
            r'(keeping|sticking with|staying with) (my|the) ([sS][0-9]+|iPhone|Pixel|OnePlus)',
            r'not (upgrading|buying|getting)',
            r'(keep|stick with) (my|the) current',
            r'happy with (my|the) ([sS][0-9]+|iPhone|Pixel|OnePlus)',
            r'(love|like) my ([sS][0-9]+|iPhone|Pixel|OnePlus)',
            r'my ([sS][0-9]+|iPhone|Pixel|OnePlus) (is|has been) (great|good|fine|excellent)',
            r'([sS][0-9]+|iPhone|Pixel|OnePlus).*still (good|great|working)',
            r'no reason to upgrade',
            r'no need (for|to) (upgrade|change|switch)',
            r'not worth (upgrading|switching) from',
            r'(sticking|staying) with (my|the) (old|current|existing)'
        ]
        
        is_satisfied_with_current = any(re.search(pattern, text_lower) for pattern in satisfaction_patterns)
        
        # Handle comments about keeping existing phone (usually positive about current model)
        if is_satisfied_with_current and not any(neg in text_lower for neg in ['hate', 'dislike', 'terrible', 'worst']):
            result['overall_sentiment'] = 'positive'
            result['confidence'] = 0.8  # Increased from 0.7
        
        # New: Detect feature-specific strong opinions (2024 phone features)
        feature_opinions = {
            'positive': {
                'camera': ['computational', 'ai camera', 'portrait', 'ultrawide', '200mp', '108mp', 'telephoto', 'zoom', '10x'],
                'battery': ['two day', 'all day', 'fast charging', '45w', '5000mah', 'power efficiency', 'battery life'],
                'performance': ['snapdragon 8 gen', 'a17', 'a18', 'tensor', 'no lag', 'smooth', 'fluid', 'responsive'],
                'display': ['120hz', 'adaptive', 'always on', 'bright', 'hdr', 'oled', 'amoled', 'vivid', 'micro led'],
                'design': ['premium', 'titanium', 'slim', 'lightweight', 'durable', 'sleek', 'frosted', 'matte']
            },
            'negative': {
                'camera': ['inconsistent', 'grainy', 'noisy', 'blurry', 'overprocessed', 'artificial', 'washed out'],
                'battery': ['drain', 'dies', 'overheating', 'not lasting', 'charging issues', 'battery life', 'sot'],
                'performance': ['lag', 'stutter', 'throttling', 'overheat', 'crash', 'freeze', 'slow', 'buggy'],
                'display': ['dim', 'tint', 'green', 'bleeding', 'ghosting', 'burn', 'pwm', 'flicker'],
                'design': ['fingerprint magnet', 'fragile', 'slippery', 'bulky', 'notch', 'crack', 'scratch']
            }
        }
        
        # Check each aspect for strong feature opinions
        for aspect in extracted_aspects:
            # Skip if already determined
            if aspect in result['aspects']:
                continue
            
            pos_features = sum(1 for term in feature_opinions['positive'].get(aspect, []) if term in text_lower)
            neg_features = sum(1 for term in feature_opinions['negative'].get(aspect, []) if term in text_lower)
            
            # Clear feature sentiment signals
            if pos_features > 0 and neg_features == 0:
                result['aspects'][aspect] = {'sentiment': 'positive', 'confidence': min(0.85, 0.7 + (pos_features * 0.05))}
            elif neg_features > 0 and pos_features == 0:
                result['aspects'][aspect] = {'sentiment': 'negative', 'confidence': min(0.85, 0.7 + (neg_features * 0.05))}
        
        # Check for model comparisons with newer, more specific patterns
        comparison_patterns = [
            (r'(better|worse) than (the|my) ([sS][0-9]+|iPhone|Pixel)', 'model comparison'),
            (r'(upgrade|downgrade) (from|compared to)', 'comparing to previous model'),
            (r'(switch|switching|came|coming) from (the|a) ([sS][0-9]+|iPhone|Pixel)', 'user switched devices'),
            (r'([sS][0-9]+|iPhone|Pixel) (vs|versus)', 'explicit comparison'),
            (r'prefer the ([sS][0-9]+|iPhone|Pixel)', 'preference statement'),
            (r'not as good as (the|my) ([sS][0-9]+|iPhone|Pixel)', 'negative comparison'),
            (r'(better|worse) (in|for|at) (almost|every|most) (aspect|way|thing)', 'comprehensive comparison')
        ]
        
        is_model_comparison = any(re.search(pattern, text_lower) for pattern, _ in comparison_patterns)
        
        # For comparison comments, look for clear indicators
        if is_model_comparison:
            improvement_indicators = ['better', 'improved', 'upgrade', 'superior', 'worth', 'step up', 'advancement']
            disappointment_indicators = ['worse', 'downgrade', 'disappointing', 'not worth', 'step down', 'regression', 'same']
            
            has_improvement = any(indicator in text_lower for indicator in improvement_indicators)
            has_disappointment = any(indicator in text_lower for indicator in disappointment_indicators)
            
            if has_improvement and not has_disappointment:
                result['overall_sentiment'] = 'positive'
                result['confidence'] = 0.8  # Higher confidence for comparison verdicts
            elif has_disappointment and not has_improvement:
                result['overall_sentiment'] = 'negative'
                result['confidence'] = 0.8
            else:
                # Mixed or unclear comparison
                result['overall_sentiment'] = 'neutral'
                result['confidence'] = 0.7
        
        # Run ML model prediction if no strong rules matched yet
        if result['overall_sentiment'] == 'neutral' and result['confidence'] == 0.5:
            # Run the ML model pipeline for overall sentiment
            overall_sent, overall_conf = self.predict_overall_sentiment(text)
            
            # Update the result with ML prediction
            result['overall_sentiment'] = overall_sent
            result['confidence'] = overall_conf
            
            # Calibrate overconfidence - often ML is too confident, especially with neutral
            if result['overall_sentiment'] == 'neutral' and result['confidence'] > 0.7:
                result['confidence'] = 0.65  # More realistic confidence for neutral
        
        # Analyze sentiment for each detected aspect
        for aspect in extracted_aspects:
            # Skip if aspect has already been handled by special cases
            if aspect in result['aspects']:
                continue
            
            # Get sentiment from aspect model
            sentiment, confidence = self.aspect_manager.predict_aspect_sentiment(aspect, text)
            
            # Store sentiment analysis result for this aspect
            result['aspects'][aspect] = {
                'sentiment': sentiment,
                'confidence': confidence
            }
            
            # Adjust confidence based on aspect context
            confidence = self._recalibrate_confidence(text, aspect, confidence)
            result['aspects'][aspect]['confidence'] = confidence
        
        # Adjust confidence based on text length and clarity
        word_count = len(text_lower.split())
        if word_count < 5:  # Very short comments
            # Reduce confidence for short texts
            result['confidence'] = min(result['confidence'], 0.6)
            
            # Also reduce aspect confidence values
            for aspect in result['aspects']:
                result['aspects'][aspect]['confidence'] = min(result['aspects'][aspect]['confidence'], 0.6)
        
        # Final validation check
        for aspect in result['aspects']:
            # Sanity check: ensure confidence values are between 0 and 1
            result['aspects'][aspect]['confidence'] = max(0.0, min(1.0, result['aspects'][aspect]['confidence']))
        
        result['confidence'] = max(0.0, min(1.0, result['confidence']))
        
        return result
    
    def _recalibrate_confidence(self, text, aspect, confidence):
        """
        Calibrate confidence scores for aspect sentiment predictions.
        
        Args:
            text (str): The input text
            aspect (str): The aspect being analyzed
            confidence (float): Raw confidence score
            
        Returns:
            float: Calibrated confidence score
        """
        # Ensure confidence is a float
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            # If we can't convert to float, return a default confidence
            return 0.6
            
        # Reduce overconfidence in neutral predictions
        text_lower = text.lower()
        
        # Aspect-specific calibration
        if aspect == 'battery':
            # Check for strong battery indicators
            if any(term in text_lower for term in ['battery drain', 'battery life', 'battery is bad']):
                confidence = min(confidence * 1.1, 0.9)  # Boost confidence for clear cases
                
        elif aspect == 'performance':
            # Cap performance confidence unless very strong indicators
            if confidence > 0.75:
                confidence = 0.75
                
            # Check for strong performance indicators
            if any(term in text_lower for term in ['laggy', 'slow', 'freezes', 'stutters']):
                confidence = min(confidence * 1.1, 0.8)
                
        elif aspect == 'camera':
            # Camera sentiment tends to be more reliable
            if any(term in text_lower for term in ['camera is', 'photo quality', 'picture quality']):
                confidence = min(confidence * 1.05, 0.85)
                
        elif aspect == 'design':
            # Design sentiment can be subjective, so reduce overconfidence
            if confidence > 0.8:
                confidence = 0.8
                
        elif aspect == 'display':
            # Display sentiment tends to be more factual
            if any(term in text_lower for term in ['screen is', 'display is', 'resolution']):
                confidence = min(confidence * 1.05, 0.85)
                
        elif aspect == 'price':
            # Price sentiment is often very clear
            if any(term in text_lower for term in ['expensive', 'cheap', 'overpriced', 'worth']):
                confidence = min(confidence * 1.1, 0.88)
        
        # Adjust based on text length - shorter texts should have lower confidence
        if len(text_lower.split()) < 10:
            confidence *= 0.95
            
        # Cap the maximum confidence
        confidence = min(confidence, 0.9)
        
        return confidence
    
    def analyze_batch(self, texts):
        """
        Analyze sentiment for a batch of texts.
        
        Args:
            texts (list): List of text strings
            
        Returns:
            list: List of sentiment analysis results
        """
        return [self.analyze_sentiment(text) for text in texts]
