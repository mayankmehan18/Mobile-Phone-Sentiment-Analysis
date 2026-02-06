"""
Configuration settings for the mobile phone sentiment analysis system.
"""

import os

# Get the project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# YouTube API Configuration
YOUTUBE_API_KEY = "AIzaSyCLrMoPxDQZdI6uLIYfvtFHAWsuwWpe8Y0"
MAX_COMMENTS_PER_VIDEO = 100

# Data Paths
ANNOTATED_DATA_DIR = os.path.join(PROJECT_ROOT, "annotated")
MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models/saved")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# NLP Configuration
NLTK_RESOURCES = ['punkt', 'stopwords', 'wordnet']
SPACY_MODEL = 'en_core_web_sm'

# Model Configuration
TEST_SIZE = 0.15  # Decreased test size to have more training data
RANDOM_STATE = 42
MAX_FEATURES = 20000  # Increased from 15000
N_ESTIMATORS = 250    # Increased from 200 for better ensemble learning

# Model parameters for SVM
C_VALUE = 15.0        # Increased from 10.0 for more complex decision boundaries
MAX_ITER = 2000       # Increased from 1000 to ensure convergence
KERNEL = 'linear'

# Training parameters
VALIDATION_SIZE = 0.1
CLASS_WEIGHT = 'balanced'
CROSS_VALIDATION_FOLDS = 5

# Advanced feature extraction
TEXT_PREPROCESSING = {
    'lowercase': True,
    'remove_punctuation': True,
    'remove_stopwords': True,
    'min_word_length': 2,
    'lemmatization': True,
    'stemming': False,
    'expand_contractions': True,
    'preserve_negation': True,  # Keep negation words like "not", "no", etc.
    'use_spacy': True  # Use spaCy for advanced preprocessing when available
}

# Expanded sentiment lexicons
POSITIVE_WORDS = [
    # General positive
    'good', 'great', 'excellent', 'amazing', 'awesome', 'fantastic', 'wonderful', 'superb',
    'perfect', 'best', 'better', 'superior', 'outstanding', 'exceptional', 'impressive',
    'remarkable', 'terrific', 'fabulous', 'brilliant', 'splendid', 'marvelous', 'magnificent',
    'delightful', 'pleasant', 'satisfying', 'gratifying', 'pleasing', 'enjoyable', 'nice',
    'admirable', 'commendable', 'laudable', 'praiseworthy', 'stellar', 'first-rate',
    'top-notch', 'premium', 'sublime', 'exquisite', 'flawless', 'ideal', 'impeccable',
    'pristine', 'immaculate', 'spotless', 'unblemished', 'unsullied', 'love', 'adore',
    
    # Tech-specific positive
    'fast', 'smooth', 'responsive', 'intuitive', 'stable', 'reliable', 'durable', 'portable',
    'compact', 'lightweight', 'versatile', 'cutting-edge', 'innovative', 'groundbreaking',
    'revolutionary', 'state-of-the-art', 'ergonomic', 'user-friendly', 'optimized',
    'efficient', 'productive', 'robust', 'seamless', 'elegant', 'sleek', 'stylish',
    'beautiful', 'attractive', 'crisp', 'sharp', 'vibrant', 'vivid', 'bright', 'clear',
    'detailed', 'accurate', 'precise', 'powerful', 'snappy', 'quick', 'speedy', 'swift',
    'instantaneous', 'immediate', 'compatible', 'convenient', 'handy', 'useful', 'practical',
    'capable', 'improved', 'enhanced', 'upgraded', 'advanced', 'superior', 'impressive',
    
    # Mobile-specific positive
    'longlasting', 'enduring', 'quickcharging', 'fastcharging', 'highres', 'highresolution',
    'crispdisplay', 'fastprocessor', 'lightningfast', 'snapdragon', 'applesilicon', 'amoled',
    'oled', 'ultrahd', '4k', 'hdr', 'waterproof', 'waterresistant', 'protective', 'rugged',
    'optimization', 'optimized', 'premium', 'flagship', 'lightweight', 'slim', 'thinbezels',
    'noisecancellation', 'stereospeakers', 'dolbyatmos', 'highfidelity', 'hifi', 'immersive',
    'gestures', 'customizable', 'personalized', 'aienhanced', 'machinelearning', 'bargain',
    'worthevery', 'worthit', 'recommend', 'recommended', 'exceeded', 'satisfied'
]

NEGATIVE_WORDS = [
    # General negative
    'bad', 'poor', 'terrible', 'horrible', 'awful', 'dreadful', 'abysmal', 'appalling',
    'atrocious', 'inferior', 'unsatisfactory', 'substandard', 'inadequate', 'disappointing',
    'dismal', 'lousy', 'unpleasant', 'undesirable', 'unfavorable', 'disagreeable', 'nasty',
    'offensive', 'objectionable', 'repulsive', 'disgusting', 'revolting', 'repugnant',
    'horrendous', 'horrific', 'catastrophic', 'disastrous', 'calamitous', 'cataclysmic',
    'devastating', 'ruinous', 'detrimental', 'harmful', 'damaging', 'injurious', 'hurtful',
    'noxious', 'toxic', 'poisonous', 'hate', 'detest', 'loathe', 'despise', 'abhor',
    
    # Tech-specific negative
    'slow', 'sluggish', 'unresponsive', 'laggy', 'stuttering', 'buggy', 'glitchy', 'crashy',
    'unstable', 'unreliable', 'fragile', 'breakable', 'flimsy', 'bulky', 'heavy', 'unwieldy',
    'cumbersome', 'awkward', 'unintuitive', 'complicated', 'confusing', 'convoluted',
    'inefficient', 'unproductive', 'weak', 'underpowered', 'inadequate', 'insufficient',
    'limited', 'restricted', 'constrained', 'deficient', 'lacking', 'missing', 'absent',
    'uncomfortable', 'unergonomic', 'impractical', 'unusable', 'defective', 'faulty',
    'broken', 'damaged', 'malfunctioning', 'dysfunctional', 'nonoperational', 'inoperative',
    'nonfunctional', 'useless', 'worthless', 'pointless', 'overpriced', 'expensive',
    'costly', 'pricey', 'exorbitant', 'extortionate', 'prohibitive', 'unaffordable',
    
    # Mobile-specific negative
    'drain', 'draining', 'batterydrain', 'shortbattery', 'poorperformance', 'lagging',
    'freezing', 'crashing', 'hanging', 'overheating', 'thermal', 'throttling', 'dimscreen',
    'pixelated', 'lowresolution', 'blurry', 'grainy', 'noisy', 'darkphotos', 'badcamera', 
    'poorquality', 'lowquality', 'distorted', 'crackling', 'static', 'glare', 'fingerprints',
    'scratched', 'fragile', 'brittle', 'plasticky', 'cheap', 'flimsy', 'bendgate', 'bending',
    'outdated', 'obsolete', 'incompatible', 'inconvenient', 'awkward', 'uncomfortable',
    'ripoff', 'waste', 'wasted', 'regret', 'disappointed', 'dissatisfied', 'unhappy',
    'frustrated', 'annoyed', 'annoying', 'irritating', 'exasperating', 'aggravating'
]

NEUTRAL_WORDS = [
    'okay', 'ok', 'fine', 'decent', 'average', 'standard', 'normal', 'typical', 'common',
    'regular', 'usual', 'ordinary', 'mediocre', 'fair', 'moderate', 'middle-of-the-road',
    'neither good nor bad', 'acceptable', 'adequate', 'satisfactory', 'sufficient',
    'passable', 'tolerable', 'reasonable', 'so-so', 'middling', 'intermediate',
    'medium', 'mid-range', 'center', 'balanced', 'neutral', 'impartial', 'unbiased',
    'not bad', 'not great', 'meh', 'alright', 'expected', 'as expected', 'conventional'
]

# Intensifiers and Negators
INTENSIFIERS = [
    'very', 'extremely', 'incredibly', 'remarkably', 'extraordinarily', 'exceptionally',
    'especially', 'particularly', 'notably', 'distinctly', 'markedly', 'unusually',
    'uniquely', 'absolutely', 'totally', 'completely', 'entirely', 'wholly', 'fully',
    'thoroughly', 'utterly', 'quite', 'rather', 'somewhat', 'fairly', 'pretty', 'really',
    'truly', 'genuinely', 'indeed', 'decidedly', 'emphatically', 'enormously', 'exceedingly',
    'immensely', 'intensely', 'profoundly', 'tremendously', 'substantially', 'significantly',
    'strikingly', 'super', 'so', 'too', 'insanely', 'amazingly', 'seriously', 'crazy', 'mad',
    'wicked', 'mega', 'ultra', 'hyper', 'damn', 'hella', 'massively', 'ridiculously'
]

NEGATORS = [
    'not', 'no', 'none', 'never', 'neither', 'nor', 'nowhere', 'nothing', 'nobody',
    'hardly', 'scarcely', 'barely', 'rarely', 'seldom', 'few', 'little', 'isn\'t', 'aren\'t',
    'wasn\'t', 'weren\'t', 'haven\'t', 'hasn\'t', 'hadn\'t', 'doesn\'t', 'don\'t', 'didn\'t',
    'won\'t', 'wouldn\'t', 'can\'t', 'cannot', 'couldn\'t', 'shouldn\'t', 'without', 'isnt',
    'arent', 'wasnt', 'werent', 'havent', 'hasnt', 'hadnt', 'doesnt', 'dont', 'didnt',
    'wont', 'wouldnt', 'cant', 'couldnt', 'shouldnt', 'nt'
]

# Expanded aspect keywords for more comprehensive detection
ASPECT_KEYWORDS = {
    'camera': [
        'camera', 'photo', 'picture', 'image', 'photography', 'video', 'recording', 
        'selfie', 'lens', 'zoom', 'portrait', 'ultrawide', 'megapixel', 'mp', 
        'lowlight', 'night mode', 'flash', 'focus', 'blur', 'exposure', 'photographic',
        'telephoto', 'aperture', 'sensor', 'optical', 'digital zoom', 'stabilization',
        'capture', 'shutter', 'HDR', 'dynamic range', 'raw', 'cinematic', 'macro',
        'lightroom', 'photoshop', 'editing', 'filters'
    ],
    'battery': [
        'battery', 'charging', 'charge', 'power', 'drain', 'life', 'backup', 'endurance', 
        'long lasting', 'fast charging', 'wireless charging', 'capacity', 'mah', 'runtime',
        'power bank', 'usb-c', 'plug', 'adapter', 'type-c', 'lightning', 'sot', 'screen on time',
        'overnight', 'percentage', 'optimization', 'power saving', 'energy', 'juice',
        'cable', 'charger', 'plugged', 'unplugged', 'dead', 'low battery', 'quick charge',
        'watt', 'volt', 'ampere', 'battery health', 'degradation', 'maxed out'
    ],
    'performance': [
        'performance', 'speed', 'fast', 'slow', 'lag', 'processing', 'snappy', 'responsive', 
        'processor', 'cpu', 'ram', 'memory', 'benchmark', 'chip', 'snapdragon', 'exynos', 
        'gaming', 'fps', 'multitasking', 'loading', 'app', 'application', 'running',
        'boot', 'startup', 'throttle', 'thermal', 'cooling', 'smooth', 'stuttering',
        'freezing', 'crashing', 'glitching', 'hanging', 'animation', 'optimization',
        'buffer', 'cache', 'fluid', 'Apple A', 'GPU', 'graphics', 'overheating',
        'efficiency', 'response time', 'input lag', 'software', 'OS', 'operating system',
        'android', 'ios', 'update', 'version', 'connectivity', 'bluetooth', 'wifi', 'signal',
        'cellular', '5G', 'network', 'antenna', 'latency', 'syncing', 'fingerprint'
    ],
    'display': [
        'display', 'screen', 'resolution', 'brightness', 'color', 'refresh rate', 'amoled', 
        'lcd', 'oled', 'panel', 'hdr', 'ppi', 'nits', 'contrast', 'hz', 'notch', 'bezel',
        'edge', 'curved', 'flat', 'viewing angle', 'saturation', 'vibrant', 'calibration',
        'responsive', 'touch', 'digitizer', 'pixel', 'retina', 'adaptive', 'dynamic',
        'promotion', '120hz', '90hz', '60hz', 'scrolling', 'fluid', 'peak brightness',
        'visibility', 'sunlight', 'outdoor', 'dim', 'dark mode', 'eye strain', 'blue light',
        'always on', 'punch hole', 'tear drop', 'hdr10+', 'dolby vision', 'stereo'
    ],
    'design': [
        'design', 'build', 'feel', 'body', 'glass', 'metal', 'plastic', 'premium', 'look', 
        'size', 'weight', 'thickness', 'slim', 'fingerprint', 'scanner', 'face unlock', 
        'water resistant', 'ip68', 'gorilla glass', 'ceramic', 'aluminum', 'stainless steel',
        'texture', 'grip', 'ergonomic', 'comfortable', 'slippery', 'buttons', 'port',
        'aesthetics', 'symmetry', 'minimalist', 'elegant', 'sleek', 'bulky', 'durability',
        'scratch', 'drop', 'case', 'screen protector', 'tempered glass', 'form factor',
        'profile', 'color', 'finish', 'matte', 'glossy', 'titanium', 'carbon fiber',
        'dimensions', 'unibody', 'seamless', 'chamfered', 'bevel', 'curve'
    ],
    'price': [
        'price', 'cost', 'expensive', 'cheap', 'value', 'worth', 'affordable', 'overpriced', 
        'money', 'dollar', 'dollars', '$', 'budget', 'flagship', 'premium', 'mid-range', 
        'high-end', 'low-end', 'entry-level', 'deal', 'bargain', 'discount', 'retail',
        'msrp', 'investment', 'rip-off', 'value for money', 'bang for buck', 'sale',
        'promotion', 'refurbished', 'pre-owned', 'second hand', 'resale', 'depreciation',
        'payment', 'installment', 'financing', 'credit', 'trade-in', 'upgrade', 'pricey',
        'economical', 'inexpensive', 'costly', 'return', 'refund', 'warranty', 'protection'
    ]
}

# Sentiment analysis configuration
SENTIMENT_CONFIG = {
    'rule_based_weight': 0.3,
    'ml_weight': 0.7,
    'neutral_sentiment_threshold': 0.15,  # Reduced from 0.2 to make neutral classification less frequent
    'positive_sentiment_threshold': 0.15,  # Reduced from 0.2 to make positive classification more likely
    'negative_sentiment_threshold': -0.15,  # Increased from -0.2 to make negative classification more likely
    'confidence_threshold': 0.65,  # Minimum confidence to trust ML prediction
    'neutral_penalty': 0.85,  # Penalty for neutral predictions to reduce neutral bias
    'aspect_context_window': 5,  # Words to check around aspect mentions
    'nearby_sentiment_weight': 1.5,  # Weight for sentiment words near aspect mentions
    'use_hybrid_approach': True  # Enable hybrid ML + rule-based approach
}

# Model ensembling configuration
ENSEMBLE_WEIGHTS = {
    'svm': 0.6,
    'gradient_boosting': 0.2,
    'rule_based': 0.2
}

# Aspect sentiment threshold configuration
ASPECT_CONFIDENCE_THRESHOLD = 0.65  # Minimum confidence to trust model prediction

# Data augmentation settings
DATA_AUGMENTATION = {
    'enabled': True,
    'synonym_replacement': True,
    'random_swap': True,
    'multiplier': 0.3,  # Augment 30% of eligible training examples
    'min_length': 10    # Only augment texts with at least 10 words
}
