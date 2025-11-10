"""
Part-of-Speech (POS) Tagging Module
Performs POS tagging on preprocessed review comments.
"""

import pandas as pd
import nltk
from nltk import pos_tag, word_tokenize
from nltk.corpus import wordnet
from collections import Counter
import matplotlib.pyplot as plt
import os


class POSTagger:
    """
    POS Tagging for review analysis.
    Uses NLTK's statistical POS tagger (non-Transformer based).
    """
    
    def __init__(self):
        """Initialize POS tagger."""
        self._download_nltk_resources()
        self.pos_stats = {
            'total_tokens': 0,
            'pos_distribution': Counter(),
            'adjectives': Counter(),
            'verbs': Counter(),
            'nouns': Counter(),
            'adverbs': Counter()
        }
    
    def _download_nltk_resources(self):
        """Download required NLTK resources."""
        resources = ['averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'universal_tagset']
        
        for resource in resources:
            try:
                nltk.data.find(f'taggers/{resource}')
            except LookupError:
                try:
                    print(f"Downloading NLTK resource: {resource}")
                    nltk.download(resource, quiet=True)
                except:
                    pass
    
    def tag_tokens(self, tokens):
        """
        Perform POS tagging on tokens.
        
        Args:
            tokens (list or str): Word tokens
            
        Returns:
            list: List of (word, tag) tuples
        """
        if isinstance(tokens, str):
            tokens = tokens.split()
        
        if not tokens:
            return []
        
        # Perform POS tagging
        tagged = pos_tag(tokens)
        return tagged
    
    def analyze_review(self, review_text, review_tokens=None):
        """
        Analyze POS distribution in a single review.
        
        Args:
            review_text (str): Review text
            review_tokens (str or list): Pre-tokenized review (optional)
            
        Returns:
            dict: POS analysis results
        """
        # Use provided tokens or tokenize
        if review_tokens:
            if isinstance(review_tokens, str):
                tokens = review_tokens.split()
            else:
                tokens = review_tokens
        else:
            tokens = word_tokenize(review_text.lower())
        
        # Perform POS tagging
        tagged = self.tag_tokens(tokens)
        
        # Categorize by POS
        adjectives = []
        verbs = []
        nouns = []
        adverbs = []
        pos_counts = Counter()
        
        for word, tag in tagged:
            pos_counts[tag] += 1
            
            # Adjectives (JJ, JJR, JJS)
            if tag.startswith('JJ'):
                adjectives.append(word)
            # Verbs (VB, VBD, VBG, VBN, VBP, VBZ)
            elif tag.startswith('VB'):
                verbs.append(word)
            # Nouns (NN, NNS, NNP, NNPS)
            elif tag.startswith('NN'):
                nouns.append(word)
            # Adverbs (RB, RBR, RBS)
            elif tag.startswith('RB'):
                adverbs.append(word)
        
        return {
            'tagged_tokens': tagged,
            'pos_counts': pos_counts,
            'adjectives': adjectives,
            'verbs': verbs,
            'nouns': nouns,
            'adverbs': adverbs,
            'total_tokens': len(tagged)
        }
    
    def process_reviews(self, reviews_df):
        """
        Process all reviews and perform POS tagging.
        
        Args:
            reviews_df (pd.DataFrame): DataFrame with reviews
            
        Returns:
            pd.DataFrame: DataFrame with POS analysis
        """
        print("\n" + "="*70)
        print("  POS TAGGING ANALYSIS")
        print("="*70)
        
        all_tagged = []
        
        for idx, row in reviews_df.iterrows():
            # Use normalized tokens if available, otherwise use cleaned text
            if 'normalized_tokens' in row and pd.notna(row['normalized_tokens']):
                tokens = row['normalized_tokens']
            elif 'filtered_tokens' in row and pd.notna(row['filtered_tokens']):
                tokens = row['filtered_tokens']
            elif 'cleaned_text' in row and pd.notna(row['cleaned_text']):
                tokens = row['cleaned_text']
            else:
                tokens = row['comment']
            
            # Analyze review
            analysis = self.analyze_review(row.get('comment', ''), tokens)
            
            # Update statistics
            self.pos_stats['total_tokens'] += analysis['total_tokens']
            self.pos_stats['pos_distribution'].update(analysis['pos_counts'])
            self.pos_stats['adjectives'].update(analysis['adjectives'])
            self.pos_stats['verbs'].update(analysis['verbs'])
            self.pos_stats['nouns'].update(analysis['nouns'])
            self.pos_stats['adverbs'].update(analysis['adverbs'])
            
            # Add to row
            row_dict = row.to_dict()
            row_dict['pos_tagged'] = str(analysis['tagged_tokens'])
            row_dict['adjectives'] = ', '.join(analysis['adjectives'])
            row_dict['verbs'] = ', '.join(analysis['verbs'])
            row_dict['nouns'] = ', '.join(analysis['nouns'])
            row_dict['num_adjectives'] = len(analysis['adjectives'])
            row_dict['num_verbs'] = len(analysis['verbs'])
            row_dict['num_nouns'] = len(analysis['nouns'])
            
            all_tagged.append(row_dict)
            
            if (idx + 1) % 20 == 0:
                print(f"Processed {idx + 1}/{len(reviews_df)} reviews...")
        
        tagged_df = pd.DataFrame(all_tagged)
        
        self._print_pos_summary()
        
        return tagged_df
    
    def _print_pos_summary(self):
        """Print summary of POS analysis."""
        print("\n" + "="*70)
        print("  POS TAGGING SUMMARY")
        print("="*70)
        
        print(f"\nTotal tokens analyzed: {self.pos_stats['total_tokens']}")
        
        print(f"\nTop 10 POS tags:")
        for tag, count in self.pos_stats['pos_distribution'].most_common(10):
            percentage = (count / self.pos_stats['total_tokens']) * 100
            print(f"  {tag:6s}: {count:5d} ({percentage:5.2f}%)")
        
        print(f"\nTop 15 Adjectives (describing the product):")
        for word, count in self.pos_stats['adjectives'].most_common(15):
            print(f"  {word:15s}: {count:3d}")
        
        print(f"\nTop 15 Verbs (indicating actions):")
        for word, count in self.pos_stats['verbs'].most_common(15):
            print(f"  {word:15s}: {count:3d}")
        
        print(f"\nTop 15 Nouns (product features/aspects):")
        for word, count in self.pos_stats['nouns'].most_common(15):
            print(f"  {word:15s}: {count:3d}")
        
        print(f"\nPOS Distribution Insights:")
        total = self.pos_stats['total_tokens']
        adj_pct = sum(self.pos_stats['adjectives'].values()) / total * 100
        verb_pct = sum(self.pos_stats['verbs'].values()) / total * 100
        noun_pct = sum(self.pos_stats['nouns'].values()) / total * 100
        
        print(f"  - Adjectives make up {adj_pct:.2f}% of tokens (descriptive content)")
        print(f"  - Verbs make up {verb_pct:.2f}% of tokens (actions/experiences)")
        print(f"  - Nouns make up {noun_pct:.2f}% of tokens (features/entities)")
    
    def save_results(self, tagged_df, output_file='data/reviews_pos_tagged.csv'):
        """
        Save POS tagged results.
        
        Args:
            tagged_df (pd.DataFrame): Tagged DataFrame
            output_file (str): Output file path
        """
        tagged_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n✓ Saved POS tagged reviews to {output_file}")
    
    def visualize_pos_distribution(self, output_dir='data'):
        """
        Create visualization of POS distribution.
        
        Args:
            output_dir (str): Directory to save plots
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Top POS tags
        top_pos = self.pos_stats['pos_distribution'].most_common(10)
        tags, counts = zip(*top_pos)
        
        plt.figure(figsize=(12, 6))
        plt.bar(tags, counts, color='steelblue')
        plt.xlabel('POS Tag')
        plt.ylabel('Frequency')
        plt.title('Top 10 POS Tag Distribution')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'pos_distribution.png'))
        plt.close()
        
        print(f"✓ Saved POS distribution plot to {output_dir}/pos_distribution.png")


def main():
    """Main function to demonstrate POS tagging."""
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
    
    # Initialize tagger
    tagger = POSTagger()
    
    # Process reviews
    tagged_df = tagger.process_reviews(reviews_df)
    
    # Save results
    output_file = os.path.join(data_dir, 'reviews_pos_tagged.csv')
    tagger.save_results(tagged_df, output_file)
    
    # Create visualization
    tagger.visualize_pos_distribution(data_dir)


if __name__ == "__main__":
    main()
