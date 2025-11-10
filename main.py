"""
Main Pipeline Orchestrator for Product Review Analysis
Manages execution of all three phases.
"""

import os
import sys
import argparse
from datetime import datetime


def print_banner():
    """Print project banner."""
    print("\n" + "="*70)
    print("  PRODUCT REVIEW ANALYSIS - CLASSICAL NLP APPROACH")
    print("  Product: Noise Colorfit Icon 2 Smartwatch")
    print("  Platform: Flipkart")
    print("="*70)


def print_header(title):
    """Print a formatted header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def run_phase(phase_number):
    """
    Run a specific phase of the analysis.
    
    Args:
        phase_number (int): Phase number (1, 2, or 3)
    """
    if phase_number == 1:
        from phase1.run_phase1 import run_phase1
        run_phase1()
    elif phase_number == 2:
        from phase2.run_phase2 import run_phase2
        run_phase2()
    elif phase_number == 3:
        from phase3.run_phase3 import run_phase3
        run_phase3()
    else:
        print(f"Error: Invalid phase number {phase_number}")
        print("Valid phases: 1, 2, 3")


def run_all_phases():
    """Run all three phases sequentially."""
    print_banner()
    print(f"\nStarting complete pipeline at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Phase 1
    print_header("EXECUTING PHASE 1")
    from phase1.run_phase1 import run_phase1
    run_phase1()
    
    # Phase 2
    print_header("EXECUTING PHASE 2")
    from phase2.run_phase2 import run_phase2
    run_phase2()
    
    # Phase 3
    print_header("EXECUTING PHASE 3")
    from phase3.run_phase3 import run_phase3
    run_phase3()
    
    print_header("ALL PHASES COMPLETE")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def show_project_structure():
    """Display the project folder structure."""
    print_header("PROJECT STRUCTURE")
    structure = """
Product Review Analysis/
│
├── main.py                          # Main orchestrator (you are here)
├── requirements.txt                 # Python dependencies
├── PRD.txt                         # Project requirements document
│
├── phase1/                         # Phase 1: Data Acquisition & Preprocessing
│   ├── __init__.py
│   ├── run_phase1.py              # Phase 1 runner
│   ├── scraper.py                 # Web scraping module
│   ├── language_translator.py     # Translation module
│   └── data_cleaner.py            # Data cleaning module
│
├── phase2/                         # Phase 2: Syntactic & Semantic Analysis
│   ├── __init__.py
│   ├── run_phase2.py              # Phase 2 runner (to be implemented)
│   ├── pos_tagger.py              # POS tagging (coming soon)
│   ├── ner_extractor.py           # Named Entity Recognition (coming soon)
│   ├── sentiment_analyzer.py      # Sentiment analysis (coming soon)
│   ├── topic_modeler.py           # Topic modeling - LSA (coming soon)
│   └── vector_semantics.py        # TF-IDF, Word2Vec, GloVe (coming soon)
│
├── phase3/                         # Phase 3: Advanced Analysis & Application
│   ├── __init__.py
│   ├── run_phase3.py              # Phase 3 runner (to be implemented)
│   ├── review_summarizer.py       # Review summarization (coming soon)
│   └── qa_system.py               # Question answering (coming soon)
│
├── data/                           # All generated data files
│   ├── reviews.csv                # Raw scraped reviews
│   ├── reviews.json
│   ├── reviews_translated.csv     # Translated reviews
│   ├── reviews_translated.json
│   ├── reviews_cleaned.csv        # Cleaned reviews
│   └── reviews_cleaned.json
│
└── docs/                           # Documentation
    ├── README.md                   # Project overview
    ├── SETUP_GUIDE.md             # Setup instructions
    ├── PHASE1_IMPLEMENTATION.md   # Phase 1 documentation
    └── QUICK_START.md             # Quick start guide
"""
    print(structure)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Product Review Analysis - Classical NLP Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Run all phases
  python main.py --phase 1          # Run Phase 1 only
  python main.py --phase 2          # Run Phase 2 only
  python main.py --structure        # Show project structure
        """
    )
    
    parser.add_argument(
        '--phase',
        type=int,
        choices=[1, 2, 3],
        help='Run a specific phase (1, 2, or 3)'
    )
    
    parser.add_argument(
        '--structure',
        action='store_true',
        help='Show project folder structure'
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run all phases sequentially'
    )
    
    args = parser.parse_args()
    
    # Show structure and exit
    if args.structure:
        show_project_structure()
        return
    
    # Run specific phase
    if args.phase:
        print_banner()
        run_phase(args.phase)
        return
    
    # Run all phases
    if args.all or len(sys.argv) == 1:
        run_all_phases()
        return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
