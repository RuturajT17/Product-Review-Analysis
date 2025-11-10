"""
Phase 1 Runner - Data Acquisition & Preprocessing
Executes: Scraping → Translation → Cleaning
"""

import os
import sys
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase1.scraper import FlipkartReviewScraper
from phase1.language_translator import LanguageProcessor
from phase1.data_cleaner import DataCleaner
import pandas as pd


def print_header(title):
    """Print a formatted header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def run_phase1():
    """
    Execute Phase 1: Data Acquisition & Preprocessing
    
    Steps:
    1. Scrape reviews from Flipkart
    2. Detect language and translate non-English reviews
    3. Clean and normalize the data
    """
    
    # Set data directory path
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    print_header("PHASE 1: DATA ACQUISITION & PREPROCESSING")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Configuration
    PRODUCT_URL = "https://www.flipkart.com/noise-colorfit-icon-2-1-8-display-bluetooth-calling-ai-voice-assistant-smartwatch/product-reviews/itm6832a8732a227?pid=SMWGRFRYRKTTDZVJ&lid=LSTSMWGRFRYRKTTDZVJBGGVED&marketplace=FLIPKART"
    MAX_REVIEWS = 100
    MAX_PAGES = 10
    
    print(f"\nProduct: Noise Colorfit Icon 2 Smartwatch")
    print(f"Source: Flipkart")
    print(f"Target: {MAX_REVIEWS} reviews")
    print(f"Data Directory: {data_dir}")
    
    # File paths
    reviews_csv = os.path.join(data_dir, 'reviews.csv')
    reviews_json = os.path.join(data_dir, 'reviews.json')
    translated_csv = os.path.join(data_dir, 'reviews_translated.csv')
    translated_json = os.path.join(data_dir, 'reviews_translated.json')
    cleaned_csv = os.path.join(data_dir, 'reviews_cleaned.csv')
    cleaned_json = os.path.join(data_dir, 'reviews_cleaned.json')
    
    # ========================================================================
    # STEP 1: REVIEW EXTRACTION
    # ========================================================================
    print_header("STEP 1: REVIEW EXTRACTION")
    
    if os.path.exists(reviews_csv):
        user_input = input(f"\n{reviews_csv} already exists. Use existing file? (y/n): ").lower()
        if user_input == 'y':
            print("Using existing reviews.csv")
            reviews_df = pd.read_csv(reviews_csv)
        else:
            print("Scraping new reviews...")
            scraper = FlipkartReviewScraper(PRODUCT_URL)
            reviews = scraper.scrape_reviews(max_reviews=MAX_REVIEWS, max_pages=MAX_PAGES)
            scraper.save_to_csv(reviews_csv)
            scraper.save_to_json(reviews_json)
            reviews_df = pd.DataFrame(reviews)
    else:
        print("Starting web scraping...")
        scraper = FlipkartReviewScraper(PRODUCT_URL)
        reviews = scraper.scrape_reviews(max_reviews=MAX_REVIEWS, max_pages=MAX_PAGES)
        scraper.save_to_csv(reviews_csv)
        scraper.save_to_json(reviews_json)
        reviews_df = pd.DataFrame(reviews)
    
    print(f"\n✓ Step 1 Complete: {len(reviews_df)} reviews extracted")
    
    # ========================================================================
    # STEP 2: LANGUAGE IDENTIFICATION & TRANSLATION
    # ========================================================================
    print_header("STEP 2: LANGUAGE IDENTIFICATION & TRANSLATION")
    
    if os.path.exists(translated_csv):
        user_input = input(f"\n{translated_csv} already exists. Use existing file? (y/n): ").lower()
        if user_input == 'y':
            print("Using existing reviews_translated.csv")
            translated_df = pd.read_csv(translated_csv)
        else:
            print("Starting language detection and translation...")
            processor = LanguageProcessor()
            translated_df = processor.process_reviews(reviews_df)
            processor.save_processed_reviews(translated_df, csv_filename=translated_csv, 
                                            json_filename=translated_json)
    else:
        print("Starting language detection and translation...")
        processor = LanguageProcessor()
        translated_df = processor.process_reviews(reviews_df)
        processor.save_processed_reviews(translated_df, csv_filename=translated_csv, 
                                        json_filename=translated_json)
    
    print(f"\n✓ Step 2 Complete: {len(translated_df)} reviews processed")
    
    # ========================================================================
    # STEP 3: DATA CLEANING & NORMALIZATION
    # ========================================================================
    print_header("STEP 3: DATA CLEANING & NORMALIZATION")
    
    print("Starting data cleaning and normalization...")
    cleaner = DataCleaner(use_lemmatization=True)
    cleaned_df = cleaner.process_dataframe(translated_df)
    cleaner.save_cleaned_data(cleaned_df, csv_filename=cleaned_csv, 
                             json_filename=cleaned_json)
    
    print(f"\n✓ Step 3 Complete: {len(cleaned_df)} reviews cleaned")
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print_header("PHASE 1 COMPLETE - SUMMARY")
    
    print(f"\nTotal reviews processed: {len(cleaned_df)}")
    print(f"\nGenerated files in '{data_dir}':")
    print(f"  1. reviews.csv - Raw scraped reviews")
    print(f"  2. reviews.json - Raw scraped reviews (JSON)")
    print(f"  3. reviews_translated.csv - Reviews with translations")
    print(f"  4. reviews_translated.json - Reviews with translations (JSON)")
    print(f"  5. reviews_cleaned.csv - Final cleaned and normalized reviews")
    print(f"  6. reviews_cleaned.json - Final cleaned and normalized reviews (JSON)")
    
    print(f"\nKey statistics:")
    if 'detected_language' in cleaned_df.columns:
        lang_dist = cleaned_df['detected_language'].value_counts()
        print(f"\nLanguage distribution:")
        for lang, count in lang_dist.items():
            print(f"  - {lang}: {count} reviews")
    
    if 'is_translated' in cleaned_df.columns:
        translated_count = cleaned_df['is_translated'].sum()
        print(f"\nTranslated reviews: {translated_count}")
    
    if 'num_tokens' in cleaned_df.columns:
        avg_tokens = cleaned_df['num_tokens'].mean()
        print(f"Average tokens per review: {avg_tokens:.2f}")
    
    print(f"\n{'='*70}")
    print(f"✓ Phase 1 completed successfully!")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")
    
    # Display sample cleaned review
    print_header("SAMPLE CLEANED REVIEW")
    sample = cleaned_df.iloc[0]
    print(f"\nRating: {sample.get('rating', 'N/A')}")
    print(f"Original comment: {sample.get('comment', 'N/A')[:150]}...")
    print(f"Cleaned text: {sample.get('cleaned_text', 'N/A')[:150]}...")
    print(f"Normalized tokens: {sample.get('normalized_tokens', 'N/A')[:150]}...")
    
    print("\n" + "="*70)
    print("Ready for Phase 2: Syntactic & Semantic Analysis")
    print("="*70 + "\n")
    
    return cleaned_df


if __name__ == "__main__":
    try:
        run_phase1()
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
