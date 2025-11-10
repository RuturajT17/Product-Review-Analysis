"""
Named Entity Recognition (NER) Module
Extracts relevant entities from reviews using statistical NER.
"""

import pandas as pd
import nltk
from nltk import ne_chunk, pos_tag, word_tokenize
from nltk.tree import Tree
from collections import Counter, defaultdict
import re
import os


class NERExtractor:
    """
    Named Entity Recognition for product reviews.
    Uses NLTK's statistical NER (non-Transformer based).
    """
    
    def __init__(self):
        """Initialize NER extractor."""
        self._download_nltk_resources()
        self.entity_stats = {
            'PERSON': Counter(),
            'ORGANIZATION': Counter(),
            'GPE': Counter(),  # Geo-Political Entity
            'PRODUCT': Counter(),
            'BRAND': Counter(),
            'FEATURE': Counter(),
            'all_entities': Counter()
        }
        
        # Product-specific patterns
        self.product_patterns = self._define_product_patterns()
    
    def _download_nltk_resources(self):
        """Download required NLTK resources."""
        resources = ['maxent_ne_chunker', 'maxent_ne_chunker_tab', 'words']
        
        for resource in resources:
            try:
                nltk.data.find(f'chunkers/{resource}')
            except LookupError:
                try:
                    nltk.data.find(f'corpora/{resource}')
                except LookupError:
                    print(f"Downloading NLTK resource: {resource}")
                    try:
                        nltk.download(resource, quiet=True)
                    except:
                        pass
    
    def _define_product_patterns(self):
        """
        Define patterns for product features, brands, etc.
        Specific to smartwatch reviews.
        """
        return {
            'brands': [
                r'\bnoise\b', r'\bapple\b', r'\bsamsung\b', r'\bfitbit\b',
                r'\bgarmin\b', r'\bmi\b', r'\brealme\b', r'\bboat\b'
            ],
            'features': [
                r'\bbattery\s*life\b', r'\bdisplay\b', r'\bscreen\b',
                r'\bbluetooth\b', r'\bcalling\b', r'\bvoice\s*assistant\b',
                r'\bwatch\s*face\b', r'\bstrap\b', r'\bband\b',
                r'\bfitness\s*tracker\b', r'\bheart\s*rate\b', r'\bstep\s*counter\b',
                r'\bsleep\s*tracking\b', r'\bwater\s*resistant\b', r'\bcharging\b',
                r'\bnotification\b', r'\bsensor\b', r'\btouch\b', r'\bprice\b',
                r'\bquality\b', r'\bdesign\b', r'\bbuild\b', r'\bvalue\b'
            ],
            'adjectives': [
                r'\bgood\b', r'\bgreat\b', r'\bexcellent\b', r'\bbest\b', r'\bnice\b',
                r'\bbad\b', r'\bpoor\b', r'\bworst\b', r'\bterrible\b',
                r'\bamazing\b', r'\bawesome\b', r'\bsuperb\b'
            ]
        }
    
    def extract_entities_nltk(self, text):
        """
        Extract named entities using NLTK's NE chunker.
        
        Args:
            text (str): Input text
            
        Returns:
            list: List of (entity, type) tuples
        """
        if not text or not isinstance(text, str):
            return []
        
        # Tokenize and POS tag
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        
        # NE chunking
        try:
            chunks = ne_chunk(pos_tags, binary=False)
        except:
            return []
        
        entities = []
        
        # Extract named entities
        for chunk in chunks:
            if isinstance(chunk, Tree):
                entity_text = ' '.join([token for token, pos in chunk.leaves()])
                entity_type = chunk.label()
                entities.append((entity_text, entity_type))
        
        return entities
    
    def extract_entities_pattern(self, text):
        """
        Extract product-specific entities using patterns.
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Dictionary of entity types and their matches
        """
        text_lower = text.lower()
        
        extracted = {
            'brands': [],
            'features': [],
            'adjectives': []
        }
        
        # Extract brands
        for pattern in self.product_patterns['brands']:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            extracted['brands'].extend(matches)
        
        # Extract features
        for pattern in self.product_patterns['features']:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            extracted['features'].extend(matches)
        
        # Extract descriptive adjectives
        for pattern in self.product_patterns['adjectives']:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            extracted['adjectives'].extend(matches)
        
        return extracted
    
    def analyze_review(self, review_text):
        """
        Extract all entities from a review.
        
        Args:
            review_text (str): Review text
            
        Returns:
            dict: Extracted entities
        """
        # NLTK NER
        nltk_entities = self.extract_entities_nltk(review_text)
        
        # Pattern-based extraction
        pattern_entities = self.extract_entities_pattern(review_text)
        
        return {
            'nltk_entities': nltk_entities,
            'brands': pattern_entities['brands'],
            'features': pattern_entities['features'],
            'adjectives': pattern_entities['adjectives']
        }
    
    def process_reviews(self, reviews_df):
        """
        Process all reviews and extract entities.
        
        Args:
            reviews_df (pd.DataFrame): DataFrame with reviews
            
        Returns:
            pd.DataFrame: DataFrame with NER analysis
        """
        print("\n" + "="*70)
        print("  NAMED ENTITY RECOGNITION (NER)")
        print("="*70)
        
        all_ner = []
        
        for idx, row in reviews_df.iterrows():
            # Get review text
            review_text = row.get('comment', '') or row.get('cleaned_text', '')
            
            # Extract entities
            entities = self.analyze_review(review_text)
            
            # Update statistics
            for entity, etype in entities['nltk_entities']:
                # Ensure entity type exists in stats dictionary
                if etype not in self.entity_stats:
                    self.entity_stats[etype] = defaultdict(int)
                self.entity_stats[etype][entity] += 1
                self.entity_stats['all_entities'][entity] += 1
            
            for brand in entities['brands']:
                self.entity_stats['BRAND'][brand] += 1
            
            for feature in entities['features']:
                self.entity_stats['FEATURE'][feature] += 1
            
            # Add to row
            row_dict = row.to_dict()
            row_dict['entities_nltk'] = str(entities['nltk_entities'])
            row_dict['brands_mentioned'] = ', '.join(set(entities['brands']))
            row_dict['features_mentioned'] = ', '.join(set(entities['features']))
            row_dict['descriptive_adjectives'] = ', '.join(set(entities['adjectives']))
            row_dict['num_entities'] = len(entities['nltk_entities'])
            row_dict['num_features'] = len(set(entities['features']))
            
            all_ner.append(row_dict)
            
            if (idx + 1) % 20 == 0:
                print(f"Processed {idx + 1}/{len(reviews_df)} reviews...")
        
        ner_df = pd.DataFrame(all_ner)
        
        self._print_ner_summary()
        
        return ner_df
    
    def _print_ner_summary(self):
        """Print summary of NER analysis."""
        print("\n" + "="*70)
        print("  NER SUMMARY")
        print("="*70)
        
        print(f"\nTop 10 Most Mentioned Entities (NLTK NER):")
        for entity, count in self.entity_stats['all_entities'].most_common(10):
            print(f"  {entity:30s}: {count:3d}")
        
        print(f"\nTop Brands Mentioned:")
        for brand, count in self.entity_stats['BRAND'].most_common(10):
            print(f"  {brand:20s}: {count:3d}")
        
        print(f"\nTop 20 Product Features Discussed:")
        for feature, count in self.entity_stats['FEATURE'].most_common(20):
            print(f"  {feature:25s}: {count:3d}")
        
        if self.entity_stats['PERSON']:
            print(f"\nTop Persons Mentioned:")
            for person, count in self.entity_stats['PERSON'].most_common(5):
                print(f"  {person:20s}: {count:3d}")
        
        if self.entity_stats['ORGANIZATION']:
            print(f"\nTop Organizations Mentioned:")
            for org, count in self.entity_stats['ORGANIZATION'].most_common(5):
                print(f"  {org:20s}: {count:3d}")
        
        print(f"\nEntity Context Analysis:")
        print(f"  - Total unique entities extracted: {len(self.entity_stats['all_entities'])}")
        print(f"  - Total unique brands mentioned: {len(self.entity_stats['BRAND'])}")
        print(f"  - Total unique features discussed: {len(self.entity_stats['FEATURE'])}")
        
        # Most common feature
        if self.entity_stats['FEATURE']:
            top_feature, top_count = self.entity_stats['FEATURE'].most_common(1)[0]
            print(f"  - Most discussed feature: '{top_feature}' ({top_count} mentions)")
    
    def save_results(self, ner_df, output_file='data/reviews_ner.csv'):
        """
        Save NER results.
        
        Args:
            ner_df (pd.DataFrame): NER DataFrame
            output_file (str): Output file path
        """
        ner_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n✓ Saved NER results to {output_file}")
    
    def get_entity_contexts(self, reviews_df, entity, window=5):
        """
        Get context windows around entity mentions.
        
        Args:
            reviews_df (pd.DataFrame): Reviews DataFrame
            entity (str): Entity to find
            window (int): Word window around entity
            
        Returns:
            list: List of context strings
        """
        contexts = []
        
        for idx, row in reviews_df.iterrows():
            text = row.get('comment', '') or row.get('cleaned_text', '')
            tokens = text.lower().split()
            
            for i, token in enumerate(tokens):
                if entity.lower() in token:
                    start = max(0, i - window)
                    end = min(len(tokens), i + window + 1)
                    context = ' '.join(tokens[start:end])
                    contexts.append(context)
        
        return contexts


def main():
    """Main function to demonstrate NER extraction."""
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
    
    # Initialize NER extractor
    extractor = NERExtractor()
    
    # Process reviews
    ner_df = extractor.process_reviews(reviews_df)
    
    # Save results
    output_file = os.path.join(data_dir, 'reviews_ner.csv')
    extractor.save_results(ner_df, output_file)
    
    # Show context for a specific entity
    print("\n" + "="*70)
    print("  SAMPLE ENTITY CONTEXT: 'battery'")
    print("="*70)
    contexts = extractor.get_entity_contexts(reviews_df, 'battery', window=5)
    for i, context in enumerate(contexts[:5], 1):
        print(f"\n{i}. ...{context}...")


if __name__ == "__main__":
    main()
