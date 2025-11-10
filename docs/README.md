# Product Review Analysis - Phase 1

## Overview
This project implements Phase 1 of a comprehensive Product Review Analysis system using classical NLP techniques. The analysis focuses on the **Noise Colorfit Icon 2 Smartwatch** from Flipkart.

## Product Details
- **Product**: Noise Colorfit Icon 2 (1.8" Display, Bluetooth Calling, AI Voice Assistant)
- **Source**: Flipkart
- **URL**: [View Product](https://www.flipkart.com/noise-colorfit-icon-2-1-8-display-bluetooth-calling-ai-voice-assistant-smartwatch/product-reviews/itm6832a8732a227)

## Phase 1: Data Acquisition & Preprocessing

### Components Implemented

#### 1. Review Extraction (`scraper.py`)
- **Technology**: Selenium WebDriver + BeautifulSoup4
- **Features**:
  - Scrapes 100+ unique customer reviews
  - Handles pagination automatically
  - Extracts: rating, title, comment, reviewer name, date, helpful votes
  - Saves data in both CSV and JSON formats
  
#### 2. Language Identification & Translation (`language_translator.py`)
- **Language Detection**: langdetect (Naive Bayes-based, non-Transformer)
- **Translation**: googletrans (Google Translate API - Statistical Machine Translation)
- **Features**:
  - Automatic language detection for each review
  - Translates Hindi and other non-English reviews to English
  - Maintains sentiment consistency
  - Tracks translation statistics
  
**Translation Method**:
- Library: googletrans 4.0.0rc1
- Approach: Statistical Machine Translation (SMT)
- Non-Transformer based
  
**Limitations**:
- Subtle sentiment nuances may be lost
- Idioms and colloquialisms may not translate perfectly
- Requires internet connection
- Subject to API rate limits

#### 3. Data Cleaning & Normalization (`data_cleaner.py`)
- **Tokenization**: NLTK (word and sentence tokenization)
- **Normalization**: Lemmatization using WordNetLemmatizer
- **Features**:
  - Character encoding fixes
  - Noise removal (HTML tags, URLs, special characters)
  - Case normalization (lowercase)
  - Stop word removal
  - Lemmatization (chosen over stemming for better semantic preservation)
  
**Lemmatization Justification**:
- Produces real dictionary words
- Better preserves semantic meaning
- More suitable for sentiment analysis
- Example: "better" → "good", "running" → "run"

### File Structure
```
Product Review Analysis/
│
├── main.py                      # Main pipeline orchestrator
├── scraper.py                   # Review scraping module
├── language_translator.py       # Language detection and translation
├── data_cleaner.py             # Data cleaning and normalization
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── PRD.txt                     # Project requirements document
├── SETUP_GUIDE.md              # Setup instructions
│
└── Generated Files:
    ├── reviews.csv             # Raw scraped reviews
    ├── reviews.json            # Raw scraped reviews (JSON)
    ├── reviews_translated.csv  # Reviews with translations
    ├── reviews_translated.json # Reviews with translations (JSON)
    ├── reviews_cleaned.csv     # Final cleaned data
    └── reviews_cleaned.json    # Final cleaned data (JSON)
```

## Installation

### Prerequisites
- Python 3.10 or higher
- Google Chrome browser (for Selenium)
- Internet connection (for scraping and translation)

### Setup
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download NLTK data (automatic on first run):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
```

## Usage

### Run Complete Pipeline
Execute all three phases in sequence:
```bash
python main.py
```

### Run Individual Modules

#### 1. Scrape Reviews Only
```bash
python scraper.py
```

#### 2. Translate Reviews Only
```bash
python language_translator.py
```
*Note: Requires `reviews.csv` to exist*

#### 3. Clean Data Only
```bash
python data_cleaner.py
```
*Note: Requires `reviews_translated.csv` or `reviews.csv` to exist*

## Output Files

### 1. `reviews.csv` / `reviews.json`
Raw scraped reviews containing:
- rating
- title
- comment
- reviewer_name
- date
- helpful_votes

### 2. `reviews_translated.csv` / `reviews_translated.json`
Reviews with language processing:
- All fields from reviews.csv
- detected_language
- original_comment (for translated reviews)
- is_translated (boolean)

### 3. `reviews_cleaned.csv` / `reviews_cleaned.json`
Final cleaned and normalized data:
- All fields from reviews_translated.csv
- cleaned_text (lowercase, noise removed)
- word_tokens (all word tokens)
- filtered_tokens (stopwords removed)
- normalized_tokens (lemmatized)
- num_sentences
- num_tokens

## Technical Details

### Libraries Used
- **Web Scraping**: selenium, beautifulsoup4, webdriver-manager
- **Data Processing**: pandas, numpy
- **NLP**: nltk
- **Language Detection**: langdetect
- **Translation**: googletrans
- **Utilities**: requests, lxml

### Classical NLP Techniques
✅ No Transformer models used
✅ No Generative AI used
✅ Statistical and rule-based methods only

## Next Steps - Phase 2 & 3

### Phase 2: Syntactic & Semantic Analysis
- POS Tagging
- Named Entity Recognition (NER)
- Sentiment Analysis (Lexicon-based + LSTM)
- Topic Modeling (LSA)
- Vector Semantics (TF-IDF, Word2Vec, GloVe)

### Phase 3: Advanced Analysis
- Review Summarization
- Question Answering (simulated)

## Troubleshooting

### Common Issues

1. **Selenium WebDriver not found**
   - Solution: The script uses webdriver-manager to auto-download ChromeDriver

2. **Translation API errors**
   - Solution: Check internet connection, wait a few seconds and retry
   - Rate limiting may require delays between translations

3. **NLTK resource errors**
   - Solution: Resources are downloaded automatically on first run
   - Manual download: `python -m nltk.downloader all`

## Author
NLP Project - Classical Approach
Date: November 2025
