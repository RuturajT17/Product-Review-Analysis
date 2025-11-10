"""
Language Detection and Translation Module
Handles multilingual reviews using non-Transformer based approaches.
"""

import pandas as pd
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
from deep_translator import GoogleTranslator
import time
import re


# Set seed for consistent language detection
DetectorFactory.seed = 0


class LanguageProcessor:
    """
    Handles language identification and translation of reviews.
    Uses langdetect (based on Naive Bayes) and googletrans (Google Translate API wrapper).
    """
    
    def __init__(self):
        """Initialize the language processor with translator."""
        self.translation_stats = {
            'total_reviews': 0,
            'english_reviews': 0,
            'translated_reviews': 0,
            'failed_translations': 0,
            'languages_detected': {}
        }
    
    def detect_language(self, text):
        """
        Detect the language of given text.
        
        Args:
            text (str): Text to detect language for
            
        Returns:
            str: Language code (e.g., 'en', 'hi', 'ta')
        """
        if not text or not isinstance(text, str) or len(text.strip()) < 3:
            return 'unknown'
        
        try:
            # Clean text for better detection
            cleaned_text = re.sub(r'[^\w\s]', ' ', text)
            lang = detect(cleaned_text)
            return lang
        except LangDetectException:
            return 'unknown'
        except Exception as e:
            print(f"Error detecting language: {str(e)}")
            return 'unknown'
    
    def translate_text(self, text, source_lang='auto', target_lang='en', max_retries=3):
        """
        Translate text from source language to target language.
        
        Translation Method: Google Translate API (Statistical Machine Translation)
        - Uses phrase-based statistical models, not Transformers
        - Maintains sentence structure and context
        
        Limitations:
        - May lose subtle nuances in sentiment
        - Idioms and cultural phrases may not translate perfectly
        - Rate limiting may require delays between translations
        - Internet connection required
        
        Args:
            text (str): Text to translate
            source_lang (str): Source language code
            target_lang (str): Target language code
            max_retries (int): Maximum number of retry attempts
            
        Returns:
            dict: Translation result with original and translated text
        """
        if not text or not isinstance(text, str):
            return {
                'original': text,
                'translated': text,
                'source_lang': 'unknown',
                'success': False
            }
        
        # Limit text length for translation (GoogleTranslator has limits)
        text = text[:5000] if len(text) > 5000 else text
        
        for attempt in range(max_retries):
            try:
                # Create translator instance for this translation
                translator = GoogleTranslator(source=source_lang, target=target_lang)
                translated_text = translator.translate(text)
                
                return {
                    'original': text,
                    'translated': translated_text,
                    'source_lang': source_lang,
                    'success': True
                }
            
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(1)  # Wait before retry
                    continue
                else:
                    print(f"Translation failed after {max_retries} attempts: {str(e)}")
                    return {
                        'original': text,
                        'translated': text,  # Keep original if translation fails
                        'source_lang': source_lang,
                        'success': False
                    }
    
    def process_reviews(self, reviews_df):
        """
        Process all reviews: detect language and translate non-English reviews.
        
        Args:
            reviews_df (pd.DataFrame): DataFrame with reviews
            
        Returns:
            pd.DataFrame: Processed DataFrame with language info and translations
        """
        print("\n" + "="*50)
        print("LANGUAGE DETECTION & TRANSLATION")
        print("="*50)
        
        self.translation_stats['total_reviews'] = len(reviews_df)
        
        # Create new columns
        reviews_df['detected_language'] = ''
        reviews_df['original_comment'] = reviews_df['comment'].copy()
        reviews_df['is_translated'] = False
        
        for idx, row in reviews_df.iterrows():
            comment = row['comment']
            
            # Detect language
            lang = self.detect_language(comment)
            reviews_df.at[idx, 'detected_language'] = lang
            
            # Update language statistics
            self.translation_stats['languages_detected'][lang] = \
                self.translation_stats['languages_detected'].get(lang, 0) + 1
            
            # Translate if not English
            if lang != 'en' and lang != 'unknown':
                print(f"Translating review {idx + 1} from {lang} to English...")
                
                translation_result = self.translate_text(comment, source_lang=lang)
                
                if translation_result['success']:
                    reviews_df.at[idx, 'comment'] = translation_result['translated']
                    reviews_df.at[idx, 'is_translated'] = True
                    self.translation_stats['translated_reviews'] += 1
                else:
                    self.translation_stats['failed_translations'] += 1
                
                time.sleep(0.5)  # Rate limiting
            
            elif lang == 'en':
                self.translation_stats['english_reviews'] += 1
        
        self._print_translation_summary()
        
        return reviews_df
    
    def _print_translation_summary(self):
        """Print summary of translation process."""
        print("\n" + "="*50)
        print("TRANSLATION SUMMARY")
        print("="*50)
        print(f"Total reviews processed: {self.translation_stats['total_reviews']}")
        print(f"English reviews: {self.translation_stats['english_reviews']}")
        print(f"Translated reviews: {self.translation_stats['translated_reviews']}")
        print(f"Failed translations: {self.translation_stats['failed_translations']}")
        print(f"\nLanguages detected:")
        for lang, count in self.translation_stats['languages_detected'].items():
            print(f"  - {lang}: {count} reviews")
        
        print("\nTranslation Method Used:")
        print("  - Library: deep-translator (GoogleTranslator)")
        print("  - Approach: Statistical Machine Translation (SMT)")
        print("  - Non-Transformer based")
        
        print("\nLimitations:")
        print("  - Subtle sentiment nuances may be lost")
        print("  - Idioms and colloquialisms may not translate perfectly")
        print("  - Requires internet connection")
        print("  - Subject to API rate limits")
    
    def save_processed_reviews(self, reviews_df, csv_filename='reviews_translated.csv', 
                               json_filename='reviews_translated.json'):
        """
        Save processed reviews to files.
        
        Args:
            reviews_df (pd.DataFrame): Processed reviews DataFrame
            csv_filename (str): Output CSV filename
            json_filename (str): Output JSON filename
        """
        # Save to CSV
        reviews_df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
        print(f"\n✓ Saved translated reviews to {csv_filename}")
        
        # Save to JSON
        reviews_df.to_json(json_filename, orient='records', force_ascii=False, indent=2)
        print(f"✓ Saved translated reviews to {json_filename}")


def main():
    """Main function to demonstrate language processing."""
    
    # Load scraped reviews
    try:
        reviews_df = pd.read_csv('reviews.csv')
        print(f"Loaded {len(reviews_df)} reviews from reviews.csv")
    except FileNotFoundError:
        print("Error: reviews.csv not found. Please run scraper.py first.")
        return
    
    # Initialize processor
    processor = LanguageProcessor()
    
    # Process reviews
    processed_df = processor.process_reviews(reviews_df)
    
    # Save processed reviews
    processor.save_processed_reviews(processed_df)
    
    # Display sample translations
    translated_reviews = processed_df[processed_df['is_translated'] == True]
    if len(translated_reviews) > 0:
        print("\n" + "="*50)
        print("SAMPLE TRANSLATIONS")
        print("="*50)
        sample = translated_reviews.iloc[0]
        print(f"\nOriginal ({sample['detected_language']}): {sample['original_comment']}")
        print(f"Translated (en): {sample['comment']}")


if __name__ == "__main__":
    main()
