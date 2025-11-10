"""
Phase 2 Runner - Syntactic & Semantic Analysis

This script orchestrates all Phase 2 analysis modules:
1. POS Tagging (Part-of-Speech Analysis)
2. Named Entity Recognition (NER)
3. Sentiment Analysis (VADER + TextBlob)
4. Topic Modeling (LSA)
5. Vector Semantics (TF-IDF + SVD word vectors)

All modules use classical NLP approaches (no Transformers).
"""

import os
import sys
from datetime import datetime

# Import Phase 2 modules
from pos_tagger import POSTagger
from ner_extractor import NERExtractor
from sentiment_analyzer import SentimentAnalyzer
from topic_modeler import TopicModeler
from vector_semantics import VectorSemanticsAnalyzer


def run_phase2(input_file: str = 'data/reviews_cleaned.csv', 
               output_dir: str = 'data',
               run_pos: bool = True,
               run_ner: bool = True,
               run_sentiment: bool = True,
               run_topics: bool = True,
               run_vectors: bool = True):
    """
    Run complete Phase 2 analysis pipeline.
    
    Args:
        input_file: Path to cleaned reviews from Phase 1
        output_dir: Directory to save output files
        run_pos: Run POS tagging analysis
        run_ner: Run NER extraction
        run_sentiment: Run sentiment analysis
        run_topics: Run topic modeling
        run_vectors: Run vector semantics analysis
    """
    print(f"\n{'='*70}")
    print(f"PHASE 2: SYNTACTIC & SEMANTIC ANALYSIS")
    print(f"{'='*70}")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Input File: {input_file}")
    print(f"Output Directory: {output_dir}")
    print(f"{'='*70}\n")
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"❌ Error: Input file not found: {input_file}")
        print("Please run Phase 1 first to generate cleaned reviews.")
        return
    
    # Load reviews data once
    import pandas as pd
    df = pd.read_csv(input_file)
    print(f"✓ Loaded {len(df)} reviews from input file")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # ========================================================================
    # 1. POS TAGGING
    # ========================================================================
    if run_pos:
        try:
            print(f"\n{'='*70}")
            print(f"STEP 1/5: Part-of-Speech (POS) Tagging")
            print(f"{'='*70}")
            
            pos_tagger = POSTagger()
            pos_results = pos_tagger.process_reviews(df)
            
            # Save POS results
            pos_df = pos_results.copy()
            output_pos = os.path.join(output_dir, 'pos_tags.csv')
            pos_df.to_csv(output_pos, index=False)
            print(f"\n✓ POS tags saved to: {output_pos}")
            
            results['pos_tagging'] = {
                'total_reviews': len(pos_df),
                'total_adjectives': pos_df.get('adjectives', pd.Series()).apply(lambda x: len(eval(x)) if isinstance(x, str) and x.startswith('[') else 0).sum(),
                'total_verbs': pos_df.get('verbs', pd.Series()).apply(lambda x: len(eval(x)) if isinstance(x, str) and x.startswith('[') else 0).sum()
            }
            
            print(f"\n✅ POS Tagging completed successfully!")
            print(f"   - Analyzed {results['pos_tagging']['total_reviews']} reviews")
            print(f"   - Identified {results['pos_tagging']['total_adjectives']} adjectives")
            print(f"   - Identified {results['pos_tagging']['total_verbs']} verbs")
            
        except Exception as e:
            print(f"\n❌ Error in POS Tagging: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # ========================================================================
    # 2. NAMED ENTITY RECOGNITION
    # ========================================================================
    if run_ner:
        try:
            print(f"\n{'='*70}")
            print(f"STEP 2/5: Named Entity Recognition (NER)")
            print(f"{'='*70}")
            
            ner_extractor = NERExtractor()
            ner_results = ner_extractor.process_reviews(df)
            
            # Save NER results
            output_ner = os.path.join(output_dir, 'ner_entities.csv')
            ner_results.to_csv(output_ner, index=False)
            print(f"\n✓ NER results saved to: {output_ner}")
            
            # Count entities
            total_entities = ner_results.get('entities', pd.Series()).apply(lambda x: len(eval(x)) if isinstance(x, str) and x.startswith('[') else 0).sum()
            
            results['ner'] = {
                'total_reviews': len(ner_results),
                'total_entities': total_entities,
                'entity_type_counts': {}
            }
            
            print(f"\n✅ NER completed successfully!")
            print(f"   - Extracted entities from {results['ner']['total_reviews']} reviews")
            print(f"   - Found {results['ner']['total_entities']} entities")
            
        except Exception as e:
            print(f"\n❌ Error in NER: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # ========================================================================
    # 3. SENTIMENT ANALYSIS
    # ========================================================================
    if run_sentiment:
        try:
            print(f"\n{'='*70}")
            print(f"STEP 3/5: Sentiment Analysis")
            print(f"{'='*70}")
            
            sentiment_analyzer = SentimentAnalyzer()
            sentiment_results = sentiment_analyzer.process_reviews(df)
            
            # Save sentiment results
            output_sentiment = os.path.join(output_dir, 'sentiment_analysis.csv')
            sentiment_results.to_csv(output_sentiment, index=False)
            print(f"\n✓ Sentiment results saved to: {output_sentiment}")
            
            # Count sentiment distribution
            sentiment_dist = sentiment_results.get('sentiment_category', pd.Series()).value_counts().to_dict()
            
            results['sentiment'] = {
                'total_reviews': len(sentiment_results),
                'sentiment_distribution': {
                    'positive': sentiment_dist.get('positive', 0),
                    'neutral': sentiment_dist.get('neutral', 0),
                    'negative': sentiment_dist.get('negative', 0)
                }
            }
            
            print(f"\n✅ Sentiment Analysis completed successfully!")
            print(f"   - Analyzed {results['sentiment']['total_reviews']} reviews")
            print(f"   - Positive: {results['sentiment']['sentiment_distribution']['positive']}")
            print(f"   - Neutral: {results['sentiment']['sentiment_distribution']['neutral']}")
            print(f"   - Negative: {results['sentiment']['sentiment_distribution']['negative']}")
            
        except Exception as e:
            print(f"\n❌ Error in Sentiment Analysis: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # ========================================================================
    # 4. TOPIC MODELING
    # ========================================================================
    if run_topics:
        try:
            print(f"\n{'='*70}")
            print(f"STEP 4/5: Topic Modeling (LSA)")
            print(f"{'='*70}")
            
            topic_modeler = TopicModeler(n_topics=5)
            topic_results = topic_modeler.process_reviews(input_file, output_dir)
            results['topics'] = topic_results
            
            print(f"\n✅ Topic Modeling completed successfully!")
            print(f"   - Identified {topic_results['n_topics']} topics")
            print(f"   - Explained variance: {topic_results['explained_variance']:.2%}")
            print(f"   - Analyzed {topic_results['n_documents']} documents")
            
        except Exception as e:
            print(f"\n❌ Error in Topic Modeling: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # ========================================================================
    # 5. VECTOR SEMANTICS
    # ========================================================================
    if run_vectors:
        try:
            print(f"\n{'='*70}")
            print(f"STEP 5/5: Vector Semantics (TF-IDF + Word Vectors)")
            print(f"{'='*70}")
            
            vector_analyzer = VectorSemanticsAnalyzer()
            vector_results = vector_analyzer.process_reviews(input_file, output_dir)
            results['vector_semantics'] = vector_results
            
            print(f"\n✅ Vector Semantics completed successfully!")
            print(f"   - Vocabulary size: {vector_results['vocabulary_size']}")
            print(f"   - Word vector dimensions: {vector_results['word_vector_dimensions']}")
            print(f"   - Explained variance: {vector_results['explained_variance']:.2%}")
            
        except Exception as e:
            print(f"\n❌ Error in Vector Semantics: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print(f"\n{'='*70}")
    print(f"PHASE 2 COMPLETE")
    print(f"{'='*70}")
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nCompleted Analyses:")
    
    if run_pos and 'pos_tagging' in results:
        print(f"  ✓ POS Tagging")
    if run_ner and 'ner' in results:
        print(f"  ✓ Named Entity Recognition")
    if run_sentiment and 'sentiment' in results:
        print(f"  ✓ Sentiment Analysis")
    if run_topics and 'topics' in results:
        print(f"  ✓ Topic Modeling")
    if run_vectors and 'vector_semantics' in results:
        print(f"  ✓ Vector Semantics")
    
    print(f"\nOutput files saved to: {output_dir}/")
    print(f"{'='*70}\n")
    
    return results


def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Phase 2: Syntactic & Semantic Analysis')
    parser.add_argument('--input', type=str, default='data/reviews_cleaned.csv',
                       help='Input file (cleaned reviews from Phase 1)')
    parser.add_argument('--output', type=str, default='data',
                       help='Output directory for results')
    parser.add_argument('--skip-pos', action='store_true',
                       help='Skip POS tagging')
    parser.add_argument('--skip-ner', action='store_true',
                       help='Skip NER extraction')
    parser.add_argument('--skip-sentiment', action='store_true',
                       help='Skip sentiment analysis')
    parser.add_argument('--skip-topics', action='store_true',
                       help='Skip topic modeling')
    parser.add_argument('--skip-vectors', action='store_true',
                       help='Skip vector semantics')
    parser.add_argument('--only-pos', action='store_true',
                       help='Run only POS tagging')
    parser.add_argument('--only-ner', action='store_true',
                       help='Run only NER')
    parser.add_argument('--only-sentiment', action='store_true',
                       help='Run only sentiment analysis')
    parser.add_argument('--only-topics', action='store_true',
                       help='Run only topic modeling')
    parser.add_argument('--only-vectors', action='store_true',
                       help='Run only vector semantics')
    
    args = parser.parse_args()
    
    # Determine which modules to run
    if any([args.only_pos, args.only_ner, args.only_sentiment, 
            args.only_topics, args.only_vectors]):
        # Run only specified modules
        run_pos = args.only_pos
        run_ner = args.only_ner
        run_sentiment = args.only_sentiment
        run_topics = args.only_topics
        run_vectors = args.only_vectors
    else:
        # Run all modules except those explicitly skipped
        run_pos = not args.skip_pos
        run_ner = not args.skip_ner
        run_sentiment = not args.skip_sentiment
        run_topics = not args.skip_topics
        run_vectors = not args.skip_vectors
    
    # Run Phase 2
    results = run_phase2(
        input_file=args.input,
        output_dir=args.output,
        run_pos=run_pos,
        run_ner=run_ner,
        run_sentiment=run_sentiment,
        run_topics=run_topics,
        run_vectors=run_vectors
    )
    
    if results:
        print("Phase 2 execution completed!")
    else:
        print("Phase 2 execution completed with some errors.")


if __name__ == "__main__":
    main()
