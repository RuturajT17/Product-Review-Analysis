"""
Sentiment Analysis Module
Implements lexicon-based and LSTM-based sentiment analysis.
"""

import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class SentimentAnalyzer:
    """
    Sentiment Analysis using both lexicon-based and LSTM approaches.
    """
    
    def __init__(self):
        """Initialize sentiment analyzer."""
        # Lexicon-based analyzers
        self.vader = SentimentIntensityAnalyzer()
        
        # Statistics
        self.sentiment_stats = {
            'total_reviews': 0,
            'positive': 0,
            'negative': 0,
            'neutral': 0,
            'vader_scores': [],
            'textblob_scores': [],
            'ratings': []
        }
    
    def analyze_sentiment_vader(self, text):
        """
        Analyze sentiment using VADER (Valence Aware Dictionary and sEntiment Reasoner).
        
        VADER is specifically attuned to sentiments expressed in social media,
        and works well on texts from other domains.
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Sentiment scores
        """
        if not text or not isinstance(text, str):
            return {'neg': 0, 'neu': 0, 'pos': 0, 'compound': 0}
        
        scores = self.vader.polarity_scores(text)
        return scores
    
    def analyze_sentiment_textblob(self, text):
        """
        Analyze sentiment using TextBlob.
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Sentiment scores (polarity and subjectivity)
        """
        if not text or not isinstance(text, str):
            return {'polarity': 0, 'subjectivity': 0}
        
        blob = TextBlob(text)
        return {
            'polarity': blob.sentiment.polarity,  # -1 to 1
            'subjectivity': blob.sentiment.subjectivity  # 0 to 1
        }
    
    def categorize_sentiment(self, vader_compound, textblob_polarity):
        """
        Categorize sentiment as positive, negative, or neutral.
        
        Args:
            vader_compound (float): VADER compound score
            textblob_polarity (float): TextBlob polarity score
            
        Returns:
            str: Sentiment category
        """
        # Average the normalized scores
        avg_score = (vader_compound + textblob_polarity) / 2
        
        if avg_score >= 0.05:
            return 'positive'
        elif avg_score <= -0.05:
            return 'negative'
        else:
            return 'neutral'
    
    def extract_key_phrases(self, text, sentiment):
        """
        Extract key phrases that contribute to sentiment.
        
        Args:
            text (str): Input text
            sentiment (str): Sentiment category
            
        Returns:
            list: Key phrases
        """
        # Simple extraction based on common sentiment-bearing phrases
        positive_phrases = [
            'good', 'great', 'excellent', 'amazing', 'awesome', 'best',
            'love', 'perfect', 'nice', 'superb', 'fantastic', 'wonderful'
        ]
        
        negative_phrases = [
            'bad', 'poor', 'worst', 'terrible', 'awful', 'horrible',
            'hate', 'useless', 'waste', 'disappointed', 'disappointing'
        ]
        
        text_lower = text.lower()
        phrases = []
        
        if sentiment == 'positive':
            phrases = [p for p in positive_phrases if p in text_lower]
        elif sentiment == 'negative':
            phrases = [p for p in negative_phrases if p in text_lower]
        
        return phrases
    
    def process_reviews(self, reviews_df):
        """
        Process all reviews and perform sentiment analysis.
        
        Args:
            reviews_df (pd.DataFrame): DataFrame with reviews
            
        Returns:
            pd.DataFrame: DataFrame with sentiment analysis
        """
        print("\n" + "="*70)
        print("  SENTIMENT ANALYSIS (Lexicon-Based)")
        print("="*70)
        
        all_sentiment = []
        
        for idx, row in reviews_df.iterrows():
            # Get review text
            review_text = row.get('comment', '') or row.get('cleaned_text', '')
            rating = row.get('rating', 'N/A')
            
            # VADER analysis
            vader_scores = self.analyze_sentiment_vader(review_text)
            
            # TextBlob analysis
            textblob_scores = self.analyze_sentiment_textblob(review_text)
            
            # Categorize sentiment
            sentiment = self.categorize_sentiment(
                vader_scores['compound'],
                textblob_scores['polarity']
            )
            
            # Extract key phrases
            key_phrases = self.extract_key_phrases(review_text, sentiment)
            
            # Update statistics
            self.sentiment_stats['total_reviews'] += 1
            self.sentiment_stats[sentiment] += 1
            self.sentiment_stats['vader_scores'].append(vader_scores['compound'])
            self.sentiment_stats['textblob_scores'].append(textblob_scores['polarity'])
            
            if rating != 'N/A':
                try:
                    self.sentiment_stats['ratings'].append(int(rating))
                except:
                    pass
            
            # Add to row
            row_dict = row.to_dict()
            row_dict['vader_neg'] = vader_scores['neg']
            row_dict['vader_neu'] = vader_scores['neu']
            row_dict['vader_pos'] = vader_scores['pos']
            row_dict['vader_compound'] = vader_scores['compound']
            row_dict['textblob_polarity'] = textblob_scores['polarity']
            row_dict['textblob_subjectivity'] = textblob_scores['subjectivity']
            row_dict['sentiment'] = sentiment
            row_dict['key_phrases'] = ', '.join(key_phrases)
            
            all_sentiment.append(row_dict)
            
            if (idx + 1) % 20 == 0:
                print(f"Processed {idx + 1}/{len(reviews_df)} reviews...")
        
        sentiment_df = pd.DataFrame(all_sentiment)
        
        self._print_sentiment_summary()
        
        return sentiment_df
    
    def _print_sentiment_summary(self):
        """Print summary of sentiment analysis."""
        print("\n" + "="*70)
        print("  SENTIMENT ANALYSIS SUMMARY")
        print("="*70)
        
        total = self.sentiment_stats['total_reviews']
        pos = self.sentiment_stats['positive']
        neg = self.sentiment_stats['negative']
        neu = self.sentiment_stats['neutral']
        
        print(f"\nOverall Sentiment Distribution:")
        print(f"  Positive: {pos:3d} ({pos/total*100:5.2f}%)")
        print(f"  Negative: {neg:3d} ({neg/total*100:5.2f}%)")
        print(f"  Neutral:  {neu:3d} ({neu/total*100:5.2f}%)")
        
        print(f"\nSentiment Scores:")
        vader_avg = np.mean(self.sentiment_stats['vader_scores'])
        textblob_avg = np.mean(self.sentiment_stats['textblob_scores'])
        
        print(f"  Average VADER compound: {vader_avg:.4f} (range: -1 to +1)")
        print(f"  Average TextBlob polarity: {textblob_avg:.4f} (range: -1 to +1)")
        
        if self.sentiment_stats['ratings']:
            avg_rating = np.mean(self.sentiment_stats['ratings'])
            print(f"  Average star rating: {avg_rating:.2f}/5")
        
        print(f"\nSentiment Insights:")
        if pos > neg:
            print(f"  ✓ Product has predominantly POSITIVE sentiment")
        elif neg > pos:
            print(f"  ⚠ Product has predominantly NEGATIVE sentiment")
        else:
            print(f"  ℹ Product has BALANCED sentiment")
    
    def save_results(self, sentiment_df, output_file='data/reviews_sentiment.csv'):
        """
        Save sentiment analysis results.
        
        Args:
            sentiment_df (pd.DataFrame): Sentiment DataFrame
            output_file (str): Output file path
        """
        sentiment_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n✓ Saved sentiment analysis to {output_file}")
    
    def visualize_sentiment(self, sentiment_df, output_dir='data'):
        """
        Create sentiment visualizations.
        
        Args:
            sentiment_df (pd.DataFrame): Sentiment DataFrame
            output_dir (str): Directory to save plots
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        
        # 1. Sentiment distribution pie chart
        plt.figure(figsize=(10, 6))
        sentiment_counts = sentiment_df['sentiment'].value_counts()
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90)
        plt.title('Sentiment Distribution', fontsize=14, fontweight='bold')
        plt.savefig(os.path.join(output_dir, 'sentiment_distribution.png'))
        plt.close()
        
        # 2. Sentiment scores distribution
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(sentiment_df['vader_compound'], bins=20, color='steelblue', edgecolor='black')
        axes[0].set_xlabel('VADER Compound Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('VADER Sentiment Score Distribution')
        axes[0].axvline(0, color='red', linestyle='--', label='Neutral')
        axes[0].legend()
        
        axes[1].hist(sentiment_df['textblob_polarity'], bins=20, color='coral', edgecolor='black')
        axes[1].set_xlabel('TextBlob Polarity Score')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('TextBlob Sentiment Score Distribution')
        axes[1].axvline(0, color='red', linestyle='--', label='Neutral')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sentiment_scores.png'))
        plt.close()
        
        # 3. Sentiment vs Rating (if available)
        if 'rating' in sentiment_df.columns:
            plt.figure(figsize=(10, 6))
            sentiment_rating = sentiment_df.groupby(['sentiment', 'rating']).size().unstack(fill_value=0)
            sentiment_rating.plot(kind='bar', stacked=False, color=['#3498db', '#e67e22', '#9b59b6', '#e74c3c', '#2ecc71'])
            plt.xlabel('Sentiment')
            plt.ylabel('Count')
            plt.title('Sentiment Distribution by Star Rating')
            plt.legend(title='Rating', bbox_to_anchor=(1.05, 1))
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'sentiment_by_rating.png'))
            plt.close()
        
        print(f"✓ Saved sentiment visualizations to {output_dir}/")
    
    def get_top_positive_negative_reviews(self, sentiment_df, n=5):
        """
        Get top positive and negative reviews.
        
        Args:
            sentiment_df (pd.DataFrame): Sentiment DataFrame
            n (int): Number of reviews to return
            
        Returns:
            tuple: (top_positive, top_negative)
        """
        positive_reviews = sentiment_df[sentiment_df['sentiment'] == 'positive'].nlargest(n, 'vader_compound')
        negative_reviews = sentiment_df[sentiment_df['sentiment'] == 'negative'].nsmallest(n, 'vader_compound')
        
        return positive_reviews, negative_reviews


def main():
    """Main function to demonstrate sentiment analysis."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Load cleaned reviews
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    input_file = os.path.join(data_dir, 'reviews_cleaned.csv')
    
    try:
        reviews_df = pd.read_csv(input_file)
        print(f"Loaded {len(reviews_df)} reviews from {input_file}")
    except FileNotFoundError:
        print(f"Error: {input_file} not found. Please run Phase 1 first.")
        return
    
    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    
    # Process reviews
    sentiment_df = analyzer.process_reviews(reviews_df)
    
    # Save results
    output_file = os.path.join(data_dir, 'reviews_sentiment.csv')
    analyzer.save_results(sentiment_df, output_file)
    
    # Create visualizations
    analyzer.visualize_sentiment(sentiment_df, data_dir)
    
    # Show top positive and negative reviews
    print("\n" + "="*70)
    print("  TOP POSITIVE REVIEWS")
    print("="*70)
    pos_reviews, neg_reviews = analyzer.get_top_positive_negative_reviews(sentiment_df, n=3)
    
    for idx, row in pos_reviews.iterrows():
        print(f"\n{row['rating']} ⭐ | VADER: {row['vader_compound']:.3f}")
        print(f"Comment: {row['comment'][:200]}...")
    
    print("\n" + "="*70)
    print("  TOP NEGATIVE REVIEWS")
    print("="*70)
    
    for idx, row in neg_reviews.iterrows():
        print(f"\n{row['rating']} ⭐ | VADER: {row['vader_compound']:.3f}")
        print(f"Comment: {row['comment'][:200]}...")


if __name__ == "__main__":
    main()
