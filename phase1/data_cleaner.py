"""
Data Cleaning and Normalization Module
Performs comprehensive text preprocessing on review data.
"""

import pandas as pd
import re
import string
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
import html


class DataCleaner:
    """
    Comprehensive data cleaning and normalization for review text.
    Implements classical NLP preprocessing techniques.
    """
    
    def __init__(self, use_lemmatization=True):
        """
        Initialize the data cleaner.
        
        Args:
            use_lemmatization (bool): If True, use lemmatization; else use stemming
        """
        self.use_lemmatization = use_lemmatization
        self._download_nltk_resources()
        
        # Initialize stemmer/lemmatizer
        if use_lemmatization:
            self.lemmatizer = WordNetLemmatizer()
            self.normalizer_name = "Lemmatization (WordNetLemmatizer)"
        else:
            self.stemmer = PorterStemmer()
            self.normalizer_name = "Stemming (PorterStemmer)"
        
        # Load stopwords
        self.stop_words = set(stopwords.words('english'))
        
        # Statistics
        self.cleaning_stats = {
            'total_reviews': 0,
            'duplicates_removed': 0,
            'encoding_issues_fixed': 0,
            'avg_tokens_before': 0,
            'avg_tokens_after': 0
        }
    
    def _download_nltk_resources(self):
        """Download required NLTK resources."""
        resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'omw-1.4']
        
        for resource in resources:
            try:
                nltk.data.find(f'tokenizers/{resource}')
            except LookupError:
                try:
                    nltk.data.find(f'corpora/{resource}')
                except LookupError:
                    try:
                        nltk.data.find(f'taggers/{resource}')
                    except LookupError:
                        print(f"Downloading NLTK resource: {resource}")
                        nltk.download(resource, quiet=True)
    
    def fix_encoding_issues(self, text):
        """
        Fix character encoding issues in text.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Text with fixed encoding
        """
        if not isinstance(text, str):
            return str(text)
        
        # Decode HTML entities
        text = html.unescape(text)
        
        # Fix common encoding issues
        encoding_fixes = {
            'â€™': "'",
            'â€œ': '"',
            'â€': '"',
            'â€"': '-',
            'â€"': '--',
            'Ã©': 'é',
            'Ã¨': 'è',
            'Ã¡': 'á',
            'Ã ': 'à',
        }
        
        for wrong, correct in encoding_fixes.items():
            if wrong in text:
                text = text.replace(wrong, correct)
                self.cleaning_stats['encoding_issues_fixed'] += 1
        
        # Ensure UTF-8 encoding
        try:
            text = text.encode('utf-8', errors='ignore').decode('utf-8')
        except:
            pass
        
        return text
    
    def remove_noise(self, text, keep_emojis=True):
        """
        Remove noise from text while preserving sentiment-bearing elements.
        
        Args:
            text (str): Input text
            keep_emojis (bool): Whether to keep emojis (they convey sentiment)
            
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep important punctuation and emojis
        if keep_emojis:
            # Keep alphanumeric, spaces, and basic punctuation + emojis
            # Remove only clearly unwanted special characters
            text = re.sub(r'[^\w\s\.\,\!\?\'\"\-\:\;\(\)]+', ' ', text)
        else:
            # Remove all non-alphanumeric except basic punctuation
            text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\'\"\-]', ' ', text)
        
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove multiple punctuation
        text = re.sub(r'([!?.]){2,}', r'\1', text)
        
        return text.strip()
    
    def normalize_case(self, text):
        """
        Convert text to lowercase.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Lowercase text
        """
        return text.lower() if isinstance(text, str) else ""
    
    def tokenize_text(self, text):
        """
        Tokenize text into words and sentences.
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Dictionary with word and sentence tokens
        """
        if not isinstance(text, str) or not text.strip():
            return {'words': [], 'sentences': []}
        
        # Sentence tokenization
        sentences = sent_tokenize(text)
        
        # Word tokenization
        words = word_tokenize(text)
        
        return {
            'words': words,
            'sentences': sentences
        }
    
    def remove_stopwords(self, tokens):
        """
        Remove common stopwords from token list.
        
        Args:
            tokens (list): List of word tokens
            
        Returns:
            list: Filtered tokens without stopwords
        """
        if not isinstance(tokens, list):
            return []
        
        return [word for word in tokens if word.lower() not in self.stop_words and len(word) > 1]
    
    def normalize_words(self, tokens):
        """
        Apply lemmatization or stemming to reduce words to base form.
        
        Justification:
        - Lemmatization (chosen): Returns actual dictionary words, preserves meaning better
        - Uses WordNet lexical database for morphological analysis
        - Better for sentiment analysis as it maintains word interpretability
        - Example: "better" -> "good", "running" -> "run"
        
        Alternative (Stemming):
        - Faster but more aggressive, may produce non-words
        - Example: "running" -> "run", "better" -> "better" (doesn't reduce as well)
        
        Args:
            tokens (list): List of word tokens
            
        Returns:
            list: Normalized tokens
        """
        if not isinstance(tokens, list):
            return []
        
        normalized = []
        
        if self.use_lemmatization:
            for token in tokens:
                try:
                    # Lemmatize with POS tagging for better accuracy
                    normalized.append(self.lemmatizer.lemmatize(token, pos='v'))  # verb
                except:
                    normalized.append(token)
        else:
            for token in tokens:
                try:
                    normalized.append(self.stemmer.stem(token))
                except:
                    normalized.append(token)
        
        return normalized
    
    def clean_review(self, text):
        """
        Apply complete cleaning pipeline to a single review.
        
        Args:
            text (str): Raw review text
            
        Returns:
            dict: Cleaned review with tokens and metadata
        """
        # Step 1: Fix encoding
        text = self.fix_encoding_issues(text)
        
        # Step 2: Remove noise
        text = self.remove_noise(text, keep_emojis=True)
        
        # Step 3: Normalize case
        text_lower = self.normalize_case(text)
        
        # Step 4: Tokenize
        tokens = self.tokenize_text(text_lower)
        word_tokens = tokens['words']
        
        # Count tokens before cleaning
        tokens_before = len(word_tokens)
        
        # Step 5: Remove stopwords
        filtered_tokens = self.remove_stopwords(word_tokens)
        
        # Step 6: Normalize words (lemmatization/stemming)
        normalized_tokens = self.normalize_words(filtered_tokens)
        
        # Count tokens after cleaning
        tokens_after = len(normalized_tokens)
        
        return {
            'cleaned_text': text_lower,
            'word_tokens': word_tokens,
            'filtered_tokens': filtered_tokens,
            'normalized_tokens': normalized_tokens,
            'sentence_tokens': tokens['sentences'],
            'tokens_before': tokens_before,
            'tokens_after': tokens_after
        }
    
    def process_dataframe(self, df):
        """
        Process entire DataFrame of reviews.
        
        Args:
            df (pd.DataFrame): DataFrame with reviews
            
        Returns:
            pd.DataFrame: Cleaned DataFrame with additional columns
        """
        print("\n" + "="*50)
        print("DATA CLEANING & NORMALIZATION")
        print("="*50)
        
        self.cleaning_stats['total_reviews'] = len(df)
        
        # Remove duplicates based on comment text
        initial_count = len(df)
        df = df.drop_duplicates(subset=['comment'], keep='first')
        self.cleaning_stats['duplicates_removed'] = initial_count - len(df)
        
        # Process each review
        cleaned_data = []
        total_tokens_before = 0
        total_tokens_after = 0
        
        for idx, row in df.iterrows():
            comment = row['comment']
            
            # Clean the review
            cleaned = self.clean_review(comment)
            
            # Update statistics
            total_tokens_before += cleaned['tokens_before']
            total_tokens_after += cleaned['tokens_after']
            
            # Add cleaned data to row
            row_dict = row.to_dict()
            row_dict['cleaned_text'] = cleaned['cleaned_text']
            row_dict['word_tokens'] = ' '.join(cleaned['word_tokens'])
            row_dict['filtered_tokens'] = ' '.join(cleaned['filtered_tokens'])
            row_dict['normalized_tokens'] = ' '.join(cleaned['normalized_tokens'])
            row_dict['num_sentences'] = len(cleaned['sentence_tokens'])
            row_dict['num_tokens'] = cleaned['tokens_after']
            
            cleaned_data.append(row_dict)
            
            if (idx + 1) % 20 == 0:
                print(f"Processed {idx + 1}/{len(df)} reviews...")
        
        # Calculate averages
        self.cleaning_stats['avg_tokens_before'] = total_tokens_before / len(df)
        self.cleaning_stats['avg_tokens_after'] = total_tokens_after / len(df)
        
        cleaned_df = pd.DataFrame(cleaned_data)
        
        self._print_cleaning_summary()
        
        return cleaned_df
    
    def _print_cleaning_summary(self):
        """Print summary of cleaning process."""
        print("\n" + "="*50)
        print("CLEANING SUMMARY")
        print("="*50)
        print(f"Total reviews: {self.cleaning_stats['total_reviews']}")
        print(f"Duplicates removed: {self.cleaning_stats['duplicates_removed']}")
        print(f"Encoding issues fixed: {self.cleaning_stats['encoding_issues_fixed']}")
        print(f"Average tokens before cleaning: {self.cleaning_stats['avg_tokens_before']:.2f}")
        print(f"Average tokens after cleaning: {self.cleaning_stats['avg_tokens_after']:.2f}")
        print(f"\nNormalization method: {self.normalizer_name}")
        
        print("\nCleaning Steps Applied:")
        print("  1. Character encoding fixes")
        print("  2. Noise removal (HTML tags, URLs, special characters)")
        print("  3. Case normalization (lowercase)")
        print("  4. Tokenization (word and sentence)")
        print("  5. Stop word removal")
        print(f"  6. {self.normalizer_name}")
        
        if self.use_lemmatization:
            print("\nLemmatization Justification:")
            print("  - Produces real dictionary words")
            print("  - Better preserves semantic meaning")
            print("  - More suitable for sentiment analysis")
            print("  - Example: 'better' -> 'good', 'running' -> 'run'")
    
    def save_cleaned_data(self, df, csv_filename='reviews_cleaned.csv',
                         json_filename='reviews_cleaned.json'):
        """
        Save cleaned data to files.
        
        Args:
            df (pd.DataFrame): Cleaned DataFrame
            csv_filename (str): Output CSV filename
            json_filename (str): Output JSON filename
        """
        # Save to CSV
        df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
        print(f"\n✓ Saved cleaned reviews to {csv_filename}")
        
        # Save to JSON
        df.to_json(json_filename, orient='records', force_ascii=False, indent=2)
        print(f"✓ Saved cleaned reviews to {json_filename}")


def main():
    """Main function to demonstrate data cleaning."""
    
    # Load translated reviews
    try:
        reviews_df = pd.read_csv('reviews_translated.csv')
        print(f"Loaded {len(reviews_df)} reviews from reviews_translated.csv")
    except FileNotFoundError:
        try:
            reviews_df = pd.read_csv('reviews.csv')
            print(f"Loaded {len(reviews_df)} reviews from reviews.csv")
        except FileNotFoundError:
            print("Error: No review file found. Please run scraper.py first.")
            return
    
    # Initialize cleaner (using lemmatization)
    cleaner = DataCleaner(use_lemmatization=True)
    
    # Clean the data
    cleaned_df = cleaner.process_dataframe(reviews_df)
    
    # Save cleaned data
    cleaner.save_cleaned_data(cleaned_df)
    
    # Display sample
    print("\n" + "="*50)
    print("SAMPLE CLEANED REVIEW")
    print("="*50)
    sample = cleaned_df.iloc[0]
    print(f"\nOriginal: {sample['comment'][:200]}...")
    print(f"\nCleaned: {sample['cleaned_text'][:200]}...")
    print(f"\nNormalized tokens: {sample['normalized_tokens'][:200]}...")


if __name__ == "__main__":
    main()
