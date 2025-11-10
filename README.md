# 🌟 Product Review Analysis - Noise Colorfit Icon 2

## 📖 Overview

This project is a **comprehensive NLP-based product review analysis system** designed to extract meaningful insights from customer reviews of the **Noise Colorfit Icon 2 Smartwatch** from Flipkart. Using **classical machine learning and NLP techniques** (without Transformer models), the system processes 400+ reviews through a three-phase pipeline to uncover sentiment patterns, key features, topics, and clusters.

### 🎯 Project Objective

Analyze customer reviews to:
- Understand overall product sentiment
- Identify most discussed features (battery, display, calling, etc.)
- Discover hidden topics and themes
- Group similar reviews for better insights
- Answer common questions about product features

### 📦 Product Details

- **Product Name**: Noise Colorfit Icon 2
- **Category**: Smartwatch
- **Key Features**: 1.8" Display, Bluetooth Calling, AI Voice Assistant
- **Source**: Flipkart
- **Dataset**: 400 reviews scraped, 398 reviews cleaned and analyzed
- **Platform URL**: [View Product on Flipkart](https://www.flipkart.com/noise-colorfit-icon-2-1-8-display-bluetooth-calling-ai-voice-assistant-smartwatch/product-reviews/itm6832a8732a227)

---

## 🛠️ Technology Stack

### Core Technologies
- **Python 3.14** - Primary programming language
- **Selenium 4.38.0** - Web scraping with dynamic content
- **BeautifulSoup4 4.12.3** - HTML parsing
- **Pandas 2.2.3** - Data manipulation and analysis
- **NumPy 2.2.2** - Numerical computing

### NLP & Machine Learning Libraries
- **NLTK 3.9.2** - Natural Language Toolkit
  - POS Tagging (Perceptron-based)
  - Named Entity Recognition (MaxEnt + Regex)
  - Tokenization & Lemmatization
- **scikit-learn 1.7.2** - Machine learning algorithms
  - TF-IDF Vectorization
  - Latent Semantic Analysis (TruncatedSVD)
  - K-Means Clustering
  - Cosine Similarity
- **langdetect 1.0.9** - Language identification (Naive Bayes)
- **deep-translator 1.11.4** - Translation (Google Translate API - SMT)
- **vaderSentiment 3.3.2** - Lexicon-based sentiment analysis
- **TextBlob 0.19.0** - Text processing and sentiment

### Visualization
- **Matplotlib 3.10.1** - Python plotting library
- **Seaborn 0.13.2** - Statistical data visualization
- **Chart.js 3.x** - Interactive JavaScript charts (web UI)

### Web Technologies
- **HTML5** - Markup for dashboards
- **CSS3** - Styling (gradients, flexbox, animations)
- **JavaScript** - Interactive charts and navigation

---

# 🖥️ How to View UI - Analysis Results

## Quick Start: View Analysis Results in Browser

### Method 1: Using PowerShell Commands (Recommended)

#### Open Full Report (All Phases Combined)
```powershell
cd .\UI\
Start-Process "full_report.html"
```

#### Open Phase 1 Results (Data Collection & Cleaning)
```powershell
cd .\UI\
Start-Process "phase1.html"
```

#### Open Phase 2 Results (NLP Analysis)
```powershell
cd .\UI\
Start-Process "phase2.html"
```

#### Open Phase 3 Results (Clustering & Question Answering)
```powershell
cd .\UI\
Start-Process "phase3.html"
```

---

### Method 2: Open All UI Files at Once
```powershell
cd .\UI\
Start-Process "full_report.html"
Start-Process "phase1.html"
Start-Process "phase2.html"
Start-Process "phase3.html"
```

---

### Method 3: Using File Explorer (Double-Click)

1. Navigate to the UI folder:
   ```
   cd .\UI\
   ```

2. Double-click any of these HTML files:
   - `full_report.html` - Complete analysis (Recommended to start here)
   - `phase1.html` - Data collection results
   - `phase2.html` - NLP analysis results
   - `phase3.html` - Clustering & QA results

3. Files will open in your default web browser (Chrome, Firefox, Edge, etc.)

---



## What You'll See in Each UI

### 📊 full_report.html
- **Executive Summary** with key findings
- **All 3 phases combined** in one view
- **Navigation menu** to jump between sections
- **Complete visualizations** (charts, graphs, tables)
- **Product insights** and recommendations

### 📁 phase1.html (Data Collection & Cleaning)
- **Scraping Statistics**: 400 reviews scraped, 398 cleaned
- **Language Distribution Chart**: Languages detected
- **Translation Summary**: Reviews translated to English
- **Cleaning Process**: Before/after examples
- **Sample Reviews**: Original vs cleaned text

### 📈 phase2.html (NLP Analysis)
- **POS Tagging Results**: 3,494 tokens analyzed
  - Top adjectives: good, nice, awesome, best
  - Top nouns: watch, product, battery, display
- **Named Entity Recognition**: 21 features, 116 entities
  - Features: battery, display, price, quality, calling
- **Sentiment Analysis**: 96.73% positive, 2.26% negative, 1.01% neutral
  - Interactive sentiment bar chart
- **Topic Modeling**: 5 topics discovered using LSA
  - Product Satisfaction (36.2%)
  - Feature Satisfaction (23.4%)
  - Excellence (15.6%)
  - Quality & Performance (14.8%)
  - Value for Money (10.1%)
- **Vector Semantics**: TF-IDF top terms and semantic fields

### 🎯 phase3.html (Clustering & Question Answering)
- **Cluster Distribution**: 5 clusters with percentages
  - Cluster 0: Quality & Performance Focus (9.0%)
  - Cluster 1: General Satisfaction & Features (66.3%)
  - Cluster 2: Value for Money Focus (8.8%)
  - Cluster 3: Product Appreciation (11.3%)
  - Cluster 4: Exceptional Satisfaction (4.5%, highest rating: 4.94/5)
- **Cluster Analysis Cards**: Average ratings, sentiment, key terms
- **Representative Reviews**: Top reviews from each cluster
- **Rating Comparison Chart**: Visual comparison of cluster ratings
- **Question Answering Results**: Answers to common questions
  - Battery life insights
  - Display quality feedback
  - Calling feature reviews
  - Value for money analysis

---

## UI Features

### Interactive Elements
- ✅ **Hover Tooltips**: Hover over charts for detailed data
- ✅ **Animated Charts**: Using Chart.js library
- ✅ **Responsive Design**: Works on desktop and tablet
- ✅ **Color-Coded**: Different colors for different categories
- ✅ **Navigation Links**: Easy movement between phases

### Technologies Used
- **HTML5**: Page structure
- **CSS3**: Styling with gradients, flexbox, animations
- **JavaScript**: Chart.js for interactive visualizations
- **Chart.js 3.x**: Doughnut charts, bar charts, line charts

---



## Quick Reference

| File | Command | What It Shows |
|------|---------|---------------|
| `full_report.html` | `Start-Process "full_report.html"` | Complete analysis (all phases) |
| `phase1.html` | `Start-Process "phase1.html"` | Data collection & cleaning |
| `phase2.html` | `Start-Process "phase2.html"` | NLP analysis (POS, NER, sentiment, topics) |
| `phase3.html` | `Start-Process "phase3.html"` | Clustering & question answering |

---

** Enjoy exploring the analysis results!**

# 📁 Complete Folder Structure & File Usage

## Project Directory Tree

```
Product Review Analysis/
│
├── 📂 phase1/                                    # PHASE 1: Data Collection & Cleaning
│   ├── scraper.py                                # Web scraper using Selenium
│   │   └── USE: Scrapes reviews from Flipkart product page
│   │       • Handles pagination (button click, URL params, scroll)
│   │       • Duplicate detection using Set
│   │       • Outputs: reviews.csv, reviews.json
│   │
│   ├── language_translator.py                    # Language detection & translation
│   │   └── USE: Translates non-English reviews to English
│   │       • Detects language using langdetect (Naive Bayes)
│   │       • Translates via deep-translator (Google Translate SMT)
│   │       • Outputs: reviews_translated.csv
│   │
│   └── data_cleaner.py                           # Text cleaning & normalization
│       └── USE: Cleans and normalizes text for NLP processing
│           • Removes HTML, URLs, special characters
│           • Tokenization, stop word removal, lemmatization
│           • Outputs: reviews_cleaned.csv
│
├── 📂 phase2/                                    # PHASE 2: Syntactic & Semantic Analysis
│   ├── pos_tagger.py                             # Part-of-Speech tagging
│   │   └── USE: Tags words with grammatical categories
│   │       • Uses NLTK averaged_perceptron_tagger
│   │       • Extracts nouns, adjectives, verbs, adverbs
│   │       • Outputs: pos_tags.csv, pos_distribution.png
│   │
│   ├── ner_extractor.py                          # Named Entity Recognition
│   │   └── USE: Extracts product features and entities
│   │       • Uses NLTK ne_chunk + regex patterns
│   │       • Identifies: battery, display, price, quality, etc.
│   │       • Outputs: ner_entities.csv, ner_distribution.png
│   │
│   ├── sentiment_analyzer.py                     # Sentiment analysis
│   │   └── USE: Determines emotional tone of reviews
│   │       • VADER (lexicon-based) + TextBlob
│   │       • Categorizes: positive/negative/neutral
│   │       • Outputs: sentiment_analysis.csv, sentiment_distribution.png
│   │
│   ├── topic_modeler.py                          # Topic modeling using LSA
│   │   └── USE: Discovers latent semantic topics
│   │       • TruncatedSVD (Latent Semantic Analysis)
│   │       • TF-IDF vectorization (500 features)
│   │       • Identifies 5 topics with word distributions
│   │       • Outputs: topics.json, topics_summary.csv, 
│   │                  topic_distribution.png, topic_variance.png
│   │                  reviews_with_topics.csv, tfidf_vectorizer.pkl
│   │
│   └── vector_semantics.py                       # Vector space modeling
│       └── USE: Creates numerical text representations
│           • TF-IDF vectorization
│           • SVD for dimensionality reduction (500 → 50)
│           • Cosine similarity computation
│           • Outputs: vector_semantics.json, word_similarity.png
│
├── 📂 phase3/                                    # PHASE 3: Clustering & Question Answering
│   ├── review_summarizer.py                      # Clustering-based summarization
│   │   └── USE: Groups similar reviews into clusters
│   │       • K-Means clustering (k=5)
│   │       • TF-IDF vectorization (500 features)
│   │       • Representative review extraction (top 3 per cluster)
│   │       • Outputs: review_summary.json, representative_reviews.csv
│   │
│   └── question_answering.py                     # Feature-based QA system
│       └── USE: Answers questions about product features
│           • TF-IDF retrieval for relevant reviews
│           • Feature dictionary matching (battery, display, etc.)
│           • Sentiment aggregation per feature
│           • Outputs: qa_results.json
│
├── 📂 data/                                      # DATA FILES (Inputs & Outputs)
│   │
│   ├── reviews.csv                               # Raw scraped reviews
│   │   └── USE: Original 400 reviews from Flipkart
│   │       • Columns: rating, comment, reviewer_name, date, helpful_votes
│   │
│   ├── reviews.json                              # Raw reviews in JSON format
│   │   └── USE: Same data as reviews.csv in JSON structure
│   │
│   ├── reviews_translated.csv                    # Translated reviews
│   │   └── USE: Reviews with English translation
│   │       • Added columns: detected_language, is_translated, original_comment
│   │
│   ├── reviews_cleaned.csv                       # Cleaned reviews (398 total)
│   │   └── USE: Final cleaned dataset for analysis
│   │       • Added columns: cleaned_text, word_tokens, filtered_tokens,
│   │                        normalized_tokens, num_sentences, num_tokens
│   │
│   ├── pos_tags.csv                              # POS tagging results
│   │   └── USE: Word-level POS tags for all reviews
│   │       • Columns: review_id, word, pos_tag
│   │       • 3,494 tagged tokens
│   │
│   ├── ner_entities.csv                          # Named entities extracted
│   │   └── USE: Product features and entities found
│   │       • Columns: review_id, entity, entity_type, frequency
│   │       • 116 total entity mentions, 21 unique features
│   │
│   │
│   ├── sentiment_analysis.csv                    # Sentiment scores
│   │   └── USE: Sentiment analysis results per review
│   │       • Columns: review_id, vader_compound, textblob_polarity,
│   │                  combined_score, sentiment_category
│   │       • 385 positive, 9 negative, 4 neutral
│   │
│   │
│   ├── topics.json                               # Topic modeling results
│   │   └── USE: 5 LSA topics with top words and document assignments
│   │       • Topic names, keywords, prevalence percentages
│   │       • Document-topic distributions
│   │
│   ├── topics_summary.csv                        # Topic summary table
│   │   └── USE: Tabular format of topic information
│   │       • Columns: topic_id, topic_name, prevalence, top_words
│   │
│   ├── reviews_with_topics.csv                   # Reviews + topic assignments
│   │   └── USE: Original reviews with assigned topics
│   │       • Added columns: dominant_topic, topic_probability
│   │
│   ├── tfidf_matrix.pkl                         
│   │   └── USE: Saved TF-IDF matrix from Phase 2 vector_semantics
│   │       • Contains: matrix, vectorizer, feature_names
│   │       • Created but NOT used by any subsequent code
│   │       • Can be safely deleted (see 3_REDUNDANT_FILES.md)
│   │
│   └── word_vectors.pkl                        
│       └── USE: 50-dimensional word embeddings from SVD
│           • Contains: vectors, vocabulary, svd_model
│           • Created but NOT used by any subsequent code
│           • Can be safely deleted (see 3_REDUNDANT_FILES.md)
│   │
│   ├── vector_semantics.json                     # Vector semantics results
│   │   └── USE: TF-IDF vectors and semantic relationships
│   │       • Top TF-IDF terms per document
│   │       • Word similarity scores
│   │       • Semantic fields
│   │
│  
│
├── 📂 phase3/                                    # PHASE 3 OUTPUT FILES
│   ├── tfidf_vectorizer.pkl                      
│   │   └── USE: Saved TF-IDF model used by Phase 3 clustering
│   │       • scikit-learn TfidfVectorizer object
│   │       • **DO NOT DELETE** - Required for Phase 3
│   │       • Can be loaded with: pickle.load(open('phase3/tfidf_vectorizer.pkl', 'rb'))
│   │
│   ├── similarity_matrix.pkl                     
│   │   └── USE: Cosine similarity matrix between reviews
│   │       • Created but NOT loaded by any subsequent code
│   │       • Useful to keep for advanced  analysis
│   │       
│   │
│   ├── review_summary.json                       # Cluster summaries
│   │   └── USE: Cluster-based review summaries
│   │       • 5 clusters with themes, sizes, sentiments
│   │       • Representative reviews per cluster
│   │
│   ├── representative_reviews.csv                # Top reviews per cluster
│   │   └── USE: Best representative review from each cluster
│   │       • Columns: cluster_id, review_text, rating, sentiment
│   │
│   └── qa_results.json                           # Question answering results
│       └── USE: Answers to common product questions
│           • Feature-specific insights (battery, display, calling, etc.)
│           • Sentiment percentages per feature
│           • Example review excerpts
│
├── 📂 UI/                                        # WEB USER INTERFACE
│   ├── full_report.html                          # ⭐ Complete analysis dashboard
│   │   └── USE: View all 3 phases in one comprehensive report
│   │       • Executive summary
│   │       • All visualizations combined
│   │       • Navigation between sections
│   │
│   ├── phase1.html                               # Phase 1 results dashboard
│   │   └── USE: View data collection & cleaning results
│   │       • Scraping statistics (400 → 398 reviews)
│   │       • Language distribution chart
│   │       • Translation summary
│   │
│   ├── phase2.html                               # Phase 2 analysis dashboard
│   │   └── USE: View NLP analysis results
│   │       • POS tagging (3,494 tokens)
│   │       • NER (21 features, 116 entities)
│   │       • Sentiment (96.73% positive)
│   │       • Topics (5 LSA topics)
│   │       • Interactive Chart.js visualizations
│   │
│   └── phase3.html                               # Phase 3 clustering & QA dashboard
│       └── USE: View clustering and question answering results
│           • 5 clusters with ratings (4.50 - 4.94/5)
│           • Representative reviews
│           • QA system results
│
├── 📂 Documentation Files/
│   ├── PHASE1_TECHNICAL_EXPLANATION.txt          # Phase 1 deep-dive
│   │   └── USE: Detailed explanation of scraping, translation, cleaning
│   │
│   ├── PHASE2_TECHNICAL_EXPLANATION.txt          # Phase 2 deep-dive
│   │   └── USE: Detailed explanation of POS, NER, sentiment, topics, vectors
│   │
│   ├── PHASE3_TECHNICAL_EXPLANATION.txt          # Phase 3 deep-dive
│   │   └── USE: Detailed explanation of clustering and QA
│   │
│
├── 📂 Utility Scripts/
│   ├── run_phase1.py                             # Phase 1 automation script
│   │   └── USE: Runs all Phase 1 tasks sequentially
│   │
│   ├── run_phase2.py                             # Phase 2 automation script
│   │   └── USE: Runs all Phase 2 tasks sequentially
│   │
│   ├── run_phase3.py                             # Phase 3 automation script
│   │   └── USE: Runs all Phase 3 tasks sequentially
│
├── 📄 requirements.txt                           # Python dependencies
│   └── USE: List of all required Python packages
│       • selenium==4.38.0, beautifulsoup4==4.12.3
│       • pandas==2.2.3, numpy==2.2.2
│       • scikit-learn==1.7.2, nltk==3.9.2
│       • langdetect==1.0.9, deep-translator==1.11.4
│       • vaderSentiment==3.3.2, textblob==0.19.0
│       • matplotlib==3.10.1, seaborn==0.13.2
│
├── 📄 README.md                                  # Main project README
│   └── USE: High-level project overview and quick start
│

```

---

## File Type Summary

### Python Scripts (.py)
- **Total**: 14 files
- **Usage**: Core analysis pipeline modules
- **Location**: phase1/, phase2/, phase3/, root utility scripts

### Data Files (.csv)
- **Total**: 8 files
- **Usage**: Raw data, cleaned data, analysis results
- **Location**: data/, phase3/
- **Examples**: reviews.csv, sentiment_analysis.csv, pos_tags.csv

### JSON Files (.json)
- **Total**: 4 files
- **Usage**: Structured data for topics, vectors, summaries, QA
- **Location**: data/, phase3/
- **Examples**: topics.json, vector_semantics.json, qa_results.json

### Visualization Files (.png)
- **Total**: 6 files
- **Usage**: Charts and graphs for analysis results
- **Location**: data/
- **Examples**: sentiment_distribution.png, topic_distribution.png

### Pickle Files (.pkl)
- **Total**: 4 files 
- **Usage**: Serialized Python objects for saving models and data structures
- **How to load**:
  ```python
  import pickle
  vectorizer = pickle.load(open('phase3/tfidf_vectorizer.pkl', 'rb'))
  # Now you can use vectorizer.transform(new_texts)
  ```

### HTML Files (.html)
- **Total**: 4 files
- **Usage**: Interactive web dashboards for viewing results
- **Location**: UI/
- **Technology**: HTML5 + CSS3 + JavaScript + Chart.js


### Text Files (.txt)
- **Total**: 3 files
- **Usage**: Technical explanations 
- **Location**: root documentation files

---

## Key File Relationships

### Phase 1 Flow
```
Flipkart → scraper.py → reviews.csv → language_translator.py → reviews_translated.csv → data_cleaner.py → reviews_cleaned.csv
```

### Phase 2 Flow
```
reviews_cleaned.csv → pos_tagger.py → pos_tags.csv + pos_distribution.png
                   → ner_extractor.py → ner_entities.csv + ner_distribution.png
                   → sentiment_analyzer.py → sentiment_analysis.csv + sentiment_distribution.png
                   → topic_modeler.py → topics.json + tfidf_vectorizer.pkl + topic_distribution.png
                   → vector_semantics.py → vector_semantics.json + word_similarity.png
```

### Phase 3 Flow
```
reviews_cleaned.csv + tfidf_vectorizer.pkl → review_summarizer.py → review_summary.json + representative_reviews.csv
                                           → question_answering.py → qa_results.json
```

### UI Generation
```
All data files (CSV, JSON, PNG) → phase1.html, phase2.html, phase3.html, full_report.html
```

---

## Storage Requirements

| Category | File Count | Approximate Size | Notes |
|----------|-----------|-----------------|-------|
| Python Scripts | 14 | ~200 KB | All phases |
| CSV Data Files | 8 | ~500 KB | Reviews, analysis results |
| JSON Data Files | 4 | ~150 KB | Topics, summaries, QA |
| PNG Visualizations | 6 | ~300 KB | Charts |
| PKL Model Files | 4 | ~2.5 MB | Used in Phases |
| HTML UI Files | 4 | ~400 KB | Dashboards |
| Documentation | 11 | ~200 KB | Guides, explanations |
| **TOTAL** | **51** | **~4.25 MB** | Can reduce to ~2 MB by removing redundant PKL files |

---



# ⚡ Execution Commands - Run Project from Start

## Complete Pipeline Execution Guide

---

## 📋 Prerequisites

### 1. Install Python
- **Version**: Python 3.8 or higher (Python 3.14 recommended)
- **Download**: https://www.python.org/downloads/
- **Verify Installation**:
  ```powershell
  python --version
  ```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

**Dependencies Installed**:
- selenium==4.38.0 (Web scraping)
- beautifulsoup4==4.12.3 (HTML parsing)
- pandas==2.2.3 (Data manipulation)
- numpy==2.2.2 (Numerical computing)
- scikit-learn==1.7.2 (Machine learning)
- nltk==3.9.2 (NLP toolkit)
- langdetect==1.0.9 (Language detection)
- deep-translator==1.11.4 (Translation)
- vaderSentiment==3.3.2 (Sentiment analysis)
- textblob==0.19.0 (Text processing)
- matplotlib==3.10.1 (Plotting)
- seaborn==0.13.2 (Visualization)

### 3. Download NLTK Data
```powershell
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('maxent_ne_chunker'); nltk.download('words'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 4. Install ChromeDriver (For Web Scraping)
- **Option A**: Download from https://chromedriver.chromium.org/
- **Option B**: Install via pip:
  ```powershell
  pip install webdriver-manager
  ```

---

## 🚀 PHASE 1: Data Collection & Cleaning

### Step 1: Web Scraping (Collect Reviews)

**Command:**
```powershell
python -m phase1.scraper
```

**What It Does:**
- Scrapes product reviews from Flipkart
- Handles pagination automatically
- Removes duplicates
- Extracts: rating, comment, reviewer_name, date, helpful_votes

**Outputs:**
- `data/reviews.csv` (400 reviews)
- `data/reviews.json` (same data in JSON)

**Expected Time:** 5-10 minutes (depends on internet speed)

**Success Indicator:**
```
✓ Scraped 400 reviews
✓ Saved to data/reviews.csv
✓ Saved to data/reviews.json
```

---

### Step 2: Language Translation

**Command:**
```powershell
python -m phase1.language_translator
```

**What It Does:**
- Detects language of each review (English, Hindi, etc.)
- Translates non-English reviews to English
- Uses Google Translate API (Statistical Machine Translation)

**Inputs:**
- `data/reviews.csv`

**Outputs:**
- `data/reviews_translated.csv`

**Expected Time:** 3-5 minutes (requires internet)

**Success Indicator:**
```
✓ Detected languages for 400 reviews
✓ Translated X non-English reviews
✓ Saved to data/reviews_translated.csv
```

---

### Step 3: Data Cleaning

**Command:**
```powershell
python -m phase1.data_cleaner
```

**What It Does:**
- Removes HTML tags, URLs, special characters
- Converts to lowercase
- Tokenizes text
- Removes stop words
- Lemmatizes words (better → good)

**Inputs:**
- `data/reviews_translated.csv`

**Outputs:**
- `data/reviews_cleaned.csv` (398 reviews after removing invalid ones)

**Expected Time:** 1-2 minutes

**Success Indicator:**
```
✓ Cleaned 398 reviews (2 removed)
✓ Tokenized and lemmatized
✓ Saved to data/reviews_cleaned.csv
```

---

### Run All Phase 1 at Once (Alternative)

**Command:**
```powershell
python run_phase1.py
```

**What It Does:**
- Runs scraper.py → language_translator.py → data_cleaner.py sequentially

**Expected Total Time:** 10-15 minutes

---

## 🔍 PHASE 2: Syntactic & Semantic Analysis

### Prerequisites
- ✅ `data/reviews_cleaned.csv` must exist (from Phase 1)

---

### Step 1: POS Tagging (Part-of-Speech)

**Command:**
```powershell
python -m phase2.pos_tagger
```

**What It Does:**
- Tags each word with grammatical category (noun, verb, adjective, etc.)
- Uses NLTK averaged_perceptron_tagger
- Extracts top nouns, adjectives, verbs

**Inputs:**
- `data/reviews_cleaned.csv`

**Outputs:**
- `data/pos_tags.csv` (3,494 tagged tokens)
- `data/pos_distribution.png` (chart)

**Expected Time:** 1-2 minutes

**Success Indicator:**
```
✓ Tagged 3,494 tokens
✓ Found 54% nouns, 24% adjectives
✓ Saved to data/pos_tags.csv
```

---

### Step 2: Named Entity Recognition (NER)

**Command:**
```powershell
python -m phase2.ner_extractor
```

**What It Does:**
- Extracts product features (battery, display, price, quality, etc.)
- Uses NLTK ne_chunk + custom regex patterns
- Identifies 21 unique features

**Inputs:**
- `data/reviews_cleaned.csv`

**Outputs:**
- `data/ner_entities.csv` (116 entity mentions)
- `data/ner_distribution.png` (chart)

**Expected Time:** 1-2 minutes

**Success Indicator:**
```
✓ Extracted 116 entity mentions
✓ Found 21 unique features
✓ Top features: battery, display, price
✓ Saved to data/ner_entities.csv
```

---

### Step 3: Sentiment Analysis

**Command:**
```powershell
python -m phase2.sentiment_analyzer
```

**What It Does:**
- Analyzes emotional tone of each review
- Uses VADER (lexicon-based) + TextBlob
- Categorizes: positive, negative, neutral

**Inputs:**
- `data/reviews_cleaned.csv`

**Outputs:**
- `data/sentiment_analysis.csv` (sentiment scores for 398 reviews)
- `data/sentiment_distribution.png` (chart)

**Expected Time:** 1-2 minutes

**Success Indicator:**
```
✓ Analyzed 398 reviews
✓ 96.73% positive (385 reviews)
✓ 2.26% negative (9 reviews)
✓ 1.01% neutral (4 reviews)
✓ Saved to data/sentiment_analysis.csv
```

---

### Step 4: Topic Modeling (LSA)

**Command:**
```powershell
python -m phase2.topic_modeler
```

**What It Does:**
- Discovers 5 latent semantic topics using LSA
- Uses TruncatedSVD (Latent Semantic Analysis)
- Creates TF-IDF vectors (500 features)
- Assigns topics to each review
- **Note**: Creates `tfidf_matrix.pkl` and `word_vectors.pkl` but these are NOT used by Phase 3

**Inputs:**
- `data/reviews_cleaned.csv`

**Outputs:**
- `data/topics.json` (5 topics with keywords)
- `data/topics_summary.csv` (topic summary)
- `data/reviews_with_topics.csv` (reviews with topic assignments)
- `data/topic_distribution.png` (chart)
- `data/topic_variance.png` (variance chart)
- `data/tfidf_matrix.pkl` 
- `data/word_vectors.pkl` 

**Expected Time:** 2-3 minutes

**Success Indicator:**
```
✓ Identified 5 topics:
  1. Product Satisfaction (36.2%)
  2. Feature Satisfaction (23.4%)
  3. Excellence (15.6%)
  4. Quality & Performance (14.8%)
  5. Value for Money (10.1%)
✓ Saved to data/topics.json
```

---

### Step 5: Vector Semantics

**Command:**
```powershell
python -m phase2.vector_semantics
```

**What It Does:**
- Creates TF-IDF vectors for all reviews
- Reduces dimensionality with SVD (500 → 50 dimensions)
- Computes word similarities
- Extracts semantic fields

**Inputs:**
- `data/reviews_cleaned.csv`

**Outputs:**
- `data/vector_semantics.json` (TF-IDF terms, similarities)
- `data/word_similarity.png` (heatmap)

**Expected Time:** 2-3 minutes

**Success Indicator:**
```
✓ Created TF-IDF vectors for 398 reviews
✓ Vocabulary: 500 terms
✓ Explained variance: 58.08%
✓ Saved to data/vector_semantics.json
```

---

### Run All Phase 2 at Once (Alternative)

**Command:**
```powershell
python run_phase2.py
```

**What It Does:**
- Runs all 5 Phase 2 modules sequentially:
  1. pos_tagger.py
  2. ner_extractor.py
  3. sentiment_analyzer.py
  4. topic_modeler.py
  5. vector_semantics.py

**Expected Total Time:** 8-12 minutes

---

## 🎯 PHASE 3: Clustering & Question Answering

### Prerequisites
- ✅ `data/reviews_cleaned.csv` must exist
- ✅ `data/tfidf_vectorizer.pkl` must exist (from Phase 2 topic modeling)

---

### Step 1: Review Summarization (Clustering)

**Command:**
```powershell
python -m phase3.review_summarizer
```

**What It Does:**
- Groups similar reviews into 5 clusters using K-Means
- Creates its OWN TF-IDF vectorizer (500 features)
- Selects representative reviews from each cluster
- Analyzes sentiment distribution per cluster
- **Note**: Creates `tfidf_vectorizer.pkl` and `similarity_matrix.pkl` for potential reuse

**Inputs:**
- `data/reviews_cleaned.csv`

**Outputs:**
- `phase3/review_summary.json` (cluster summaries)
- `phase3/representative_reviews.csv` (top reviews per cluster)
- `phase3/tfidf_vectorizer.pkl` 
- `phase3/similarity_matrix.pkl` 

**Expected Time:** 2-3 minutes

**Success Indicator:**
```
✓ Created 5 clusters:
  Cluster 0: Quality & Performance Focus (9.0%, avg rating 4.50)
  Cluster 1: General Satisfaction & Features (66.3%, avg rating 4.51)
  Cluster 2: Value for Money Focus (8.8%, avg rating 4.54)
  Cluster 3: Product Appreciation (11.3%, avg rating 4.56)
  Cluster 4: Exceptional Satisfaction (4.5%, avg rating 4.94)
✓ Saved to phase3/review_summary.json
✓ Created tfidf_vectorizer.pkl and similarity_matrix.pkl
```

---

### Step 2: Question Answering System

**Command:**
```powershell
python -m phase3.question_answering
```

**What It Does:**
- Answers common questions about product features
- Uses TF-IDF retrieval to find relevant reviews
- Analyzes sentiment per feature (battery, display, calling, etc.)
- Generates comprehensive answers with examples

**Inputs:**
- `data/reviews_cleaned.csv`
- `data/sentiment_analysis.csv` (from Phase 2)

**Outputs:**
- `phase3/qa_results.json` (answers to questions)

**Expected Time:** 1-2 minutes

**Success Indicator:**
```
✓ Answered questions for 6 features:
  • Battery: 81.4% positive
  • Display: 90.5% positive
  • Calling: 85.3% positive
  • Design: 88.2% positive
  • Price: 97.1% positive
  • Quality: 92.1% positive
✓ Saved to phase3/qa_results.json
```

---

### Run All Phase 3 at Once (Alternative)

**Command:**
```powershell
python run_phase3.py
```

**What It Does:**
- Runs both Phase 3 modules sequentially:
  1. review_summarizer.py
  2. question_answering.py

**Expected Total Time:** 4-5 minutes

---

## 🌟 Complete Pipeline (All 3 Phases)

### Run Everything from Scratch

**Commands:**
```powershell
cd "C:\Users\thalk\OneDrive\Desktop\Product Review Analysis"

# Install dependencies (first time only)
pip install -r requirements.txt

# Phase 1: Data Collection & Cleaning
python run_phase1.py

# Phase 2: NLP Analysis
python run_phase2.py

# Phase 3: Clustering & QA
python run_phase3.py

# View Results
cd UI
Start-Process "full_report.html"
```

**Expected Total Time:** 25-35 minutes

---

## 📊 View Results After Execution

### Open HTML Dashboards

```powershell
cd "C:\Users\thalk\OneDrive\Desktop\Product Review Analysis\UI"

# View complete analysis
Start-Process "full_report.html"

# Or view individual phases
Start-Process "phase1.html"
Start-Process "phase2.html"
Start-Process "phase3.html"
```

---

## 📝 Quick Reference Table

| Phase | Module | Command | Time | Output |
|-------|--------|---------|------|--------|
| **Phase 1** | Scraper | `python -m phase1.scraper` | 5-10 min | reviews.csv |
| | Translator | `python -m phase1.language_translator` | 3-5 min | reviews_translated.csv |
| | Cleaner | `python -m phase1.data_cleaner` | 1-2 min | reviews_cleaned.csv |
| | **All Phase 1** | `python run_phase1.py` | 10-15 min | All above |
| **Phase 2** | POS Tagger | `python -m phase2.pos_tagger` | 1-2 min | pos_tags.csv |
| | NER | `python -m phase2.ner_extractor` | 1-2 min | ner_entities.csv |
| | Sentiment | `python -m phase2.sentiment_analyzer` | 1-2 min | sentiment_analysis.csv |
| | Topics | `python -m phase2.topic_modeler` | 2-3 min | topics.json + redundant .pkl |
| | Vectors | `python -m phase2.vector_semantics` | 2-3 min | vector_semantics.json |
| | **All Phase 2** | `python run_phase2.py` | 8-12 min | All above |
| **Phase 3** | Clustering | `python -m phase3.review_summarizer` | 2-3 min | review_summary.json + .pkl |
| | QA | `python -m phase3.question_answering` | 1-2 min | qa_results.json |
| | **All Phase 3** | `python run_phase3.py` | 4-5 min | All above |
| **View UI** | Open Reports | `Start-Process "full_report.html"` | Instant | Browser opens |

---

** All commands are ready !**
