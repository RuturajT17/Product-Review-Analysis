"""
Phase 3 Runner: Advanced Analysis & Application
Orchestrates review summarization and question answering.
"""

import os
import sys
import argparse
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase3.review_summarizer import ReviewSummarizer
from phase3.question_answering import QuestionAnsweringSystem
import pandas as pd


def run_phase3(input_file=None, output_dir=None, n_clusters=5, 
               only_summarize=False, only_qa=False, skip_summarize=False, skip_qa=False):
    """
    Run Phase 3 analysis pipeline.
    
    Args:
        input_file (str): Path to cleaned reviews CSV
        output_dir (str): Output directory path
        n_clusters (int): Number of clusters for summarization
        only_summarize (bool): Run only summarization
        only_qa (bool): Run only question answering
        skip_summarize (bool): Skip summarization
        skip_qa (bool): Skip question answering
    """
    print("="*70)
    print("PHASE 3: ADVANCED ANALYSIS & APPLICATION")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Input File: {input_file}")
    print(f"Output Directory: {output_dir}")
    print("="*70)
    
    # Default paths
    if input_file is None:
        input_file = os.path.join('data', 'reviews_cleaned.csv')
    if output_dir is None:
        output_dir = 'phase3'
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load reviews
    if not os.path.exists(input_file):
        print(f"❌ Error: Input file not found: {input_file}")
        sys.exit(1)
    
    print(f"\nLoading reviews from: {input_file}")
    reviews_df = pd.read_csv(input_file)
    print(f"✓ Loaded {len(reviews_df)} reviews from input file")
    
    # Load additional analysis results
    sentiment_file = os.path.join('phase2', 'sentiment_analysis.csv')
    sentiment_df = None
    if os.path.exists(sentiment_file):
        sentiment_df = pd.read_csv(sentiment_file)
        if 'sentiment' in sentiment_df.columns:
            reviews_df['sentiment'] = sentiment_df['sentiment']
        print(f"✓ Loaded sentiment analysis results")
    
    # Determine what to run
    run_summarization = not skip_summarize and (not only_qa)
    run_qa = not skip_qa and (not only_summarize)
    
    results = {}
    
    # Step 1: Review Summarization
    if run_summarization:
        print("\n" + "="*70)
        print("STEP 1/2: Review Summarization using Similarity Index")
        print("="*70)
        
        try:
            summarizer = ReviewSummarizer(n_clusters=n_clusters)
            summary = summarizer.summarize_reviews(reviews_df, representative_per_cluster=3)
            summarizer.save_results(summary, output_dir)
            
            results['summarization'] = {
                'status': 'success',
                'n_clusters': n_clusters,
                'n_reviews': len(reviews_df),
                'representative_reviews': len(summary['representative_reviews']) * 3
            }
            
            print(f"\n✅ Summarization completed successfully!")
            print(f"   - Identified {n_clusters} clusters")
            print(f"   - Extracted {len(summary['representative_reviews']) * 3} representative reviews")
            
        except Exception as e:
            print(f"\n❌ Error in Summarization: {str(e)}")
            import traceback
            traceback.print_exc()
            results['summarization'] = {'status': 'failed', 'error': str(e)}
    
    # Step 2: Question Answering
    if run_qa:
        print("\n" + "="*70)
        print("STEP 2/2: Question Answering System")
        print("="*70)
        
        try:
            # Load additional results
            topics_file = os.path.join('phase2', 'reviews_with_topics.csv')
            topics_df = pd.read_csv(topics_file) if os.path.exists(topics_file) else None
            
            ner_file = os.path.join('phase2', 'ner_entities.csv')
            ner_df = pd.read_csv(ner_file) if os.path.exists(ner_file) else None
            
            pos_file = os.path.join('phase2', 'pos_tags.csv')
            pos_df = pd.read_csv(pos_file) if os.path.exists(pos_file) else None
            
            # Initialize QA system
            qa_system = QuestionAnsweringSystem(
                reviews_df=reviews_df,
                sentiment_df=sentiment_df,
                topics_df=topics_df,
                ner_df=ner_df,
                pos_df=pos_df
            )
            
            # Generate answers
            qa_pairs = qa_system.generate_all_answers()
            
            # Save results
            qa_system.save_results(qa_pairs, output_dir)
            
            results['qa'] = {
                'status': 'success',
                'n_questions': len(qa_pairs)
            }
            
            print(f"\n✅ Question Answering completed successfully!")
            print(f"   - Answered {len(qa_pairs)} questions")
            
        except Exception as e:
            print(f"\n❌ Error in Question Answering: {str(e)}")
            import traceback
            traceback.print_exc()
            results['qa'] = {'status': 'failed', 'error': str(e)}
    
    # Final summary
    print("\n" + "="*70)
    print("PHASE 3 COMPLETE")
    print("="*70)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\nCompleted Analyses:")
    if run_summarization and results.get('summarization', {}).get('status') == 'success':
        print("  ✓ Review Summarization")
    if run_qa and results.get('qa', {}).get('status') == 'success':
        print("  ✓ Question Answering")
    
    print(f"\nOutput files saved to: {output_dir}/")
    print("="*70)
    
    print("\nPhase 3 execution completed!")
    
    return results


def main():
    """
    Main entry point with command-line argument parsing.
    """
    parser = argparse.ArgumentParser(
        description='Phase 3: Advanced Analysis & Application',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all Phase 3 modules
  python run_phase3.py
  
  # Run with custom input/output
  python run_phase3.py --input data/reviews_cleaned.csv --output phase3
  
  # Run only summarization
  python run_phase3.py --only-summarize
  
  # Run only question answering
  python run_phase3.py --only-qa
  
  # Custom number of clusters
  python run_phase3.py --clusters 7
  
  # Skip specific modules
  python run_phase3.py --skip-summarize
        """
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default='data/reviews_cleaned.csv',
        help='Path to input CSV file with cleaned reviews'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='phase3',
        help='Output directory path'
    )
    
    parser.add_argument(
        '--clusters',
        type=int,
        default=5,
        help='Number of clusters for review summarization'
    )
    
    parser.add_argument(
        '--only-summarize',
        action='store_true',
        help='Run only review summarization'
    )
    
    parser.add_argument(
        '--only-qa',
        action='store_true',
        help='Run only question answering'
    )
    
    parser.add_argument(
        '--skip-summarize',
        action='store_true',
        help='Skip review summarization'
    )
    
    parser.add_argument(
        '--skip-qa',
        action='store_true',
        help='Skip question answering'
    )
    
    args = parser.parse_args()
    
    # Run Phase 3
    run_phase3(
        input_file=args.input,
        output_dir=args.output,
        n_clusters=args.clusters,
        only_summarize=args.only_summarize,
        only_qa=args.only_qa,
        skip_summarize=args.skip_summarize,
        skip_qa=args.skip_qa
    )


if __name__ == "__main__":
    main()
