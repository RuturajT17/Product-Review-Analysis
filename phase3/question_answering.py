"""
Question Answering System (Simulated)
Synthesizes data-driven answers from review analysis to customer questions.
"""

import pandas as pd
import numpy as np
import json
import os
from collections import Counter


class QuestionAnsweringSystem:
    """
    Simulated QA system that answers customer questions based on review analysis.
    """
    
    def __init__(self, reviews_df, sentiment_df=None, topics_df=None, ner_df=None, pos_df=None):
        """
        Initialize QA system with analysis results.
        
        Args:
            reviews_df (pd.DataFrame): Cleaned reviews
            sentiment_df (pd.DataFrame): Sentiment analysis results
            topics_df (pd.DataFrame): Topic modeling results
            ner_df (pd.DataFrame): NER results
            pos_df (pd.DataFrame): POS tagging results
        """
        self.reviews_df = reviews_df
        self.sentiment_df = sentiment_df
        self.topics_df = topics_df
        self.ner_df = ner_df
        self.pos_df = pos_df
        
        self.questions = []
        self.answers = []
    
    def extract_feature_mentions(self, feature_keywords, context_window=10):
        """
        Extract mentions of a specific feature from reviews.
        
        Args:
            feature_keywords (list): Keywords related to the feature
            context_window (int): Number of words around keyword to extract
            
        Returns:
            list: Relevant review excerpts
        """
        mentions = []
        
        text_col = 'cleaned_text' if 'cleaned_text' in self.reviews_df.columns else 'comment'
        
        for idx, row in self.reviews_df.iterrows():
            text = str(row[text_col]).lower()
            comment = str(row['comment'])
            
            for keyword in feature_keywords:
                if keyword.lower() in text:
                    # Extract context around keyword
                    words = comment.split()
                    for i, word in enumerate(words):
                        if keyword.lower() in word.lower():
                            start = max(0, i - context_window)
                            end = min(len(words), i + context_window + 1)
                            context = ' '.join(words[start:end])
                            
                            mentions.append({
                                'rating': row['rating'],
                                'context': context,
                                'full_comment': comment,
                                'keyword': keyword
                            })
                            break
        
        return mentions
    
    def get_sentiment_for_feature(self, feature_keywords):
        """
        Get sentiment statistics for a specific feature.
        
        Args:
            feature_keywords (list): Keywords related to the feature
            
        Returns:
            dict: Sentiment statistics
        """
        mentions = self.extract_feature_mentions(feature_keywords)
        
        if not mentions:
            return {
                'total_mentions': 0,
                'avg_rating': 0,
                'positive_count': 0,
                'negative_count': 0,
                'neutral_count': 0
            }
        
        ratings = [m['rating'] for m in mentions]
        
        # Count sentiment
        positive_count = sum(1 for r in ratings if r >= 4)
        negative_count = sum(1 for r in ratings if r <= 2)
        neutral_count = sum(1 for r in ratings if r == 3)
        
        return {
            'total_mentions': len(mentions),
            'avg_rating': np.mean(ratings),
            'positive_count': positive_count,
            'negative_count': negative_count,
            'neutral_count': neutral_count,
            'mentions': mentions[:5]  # Top 5 mentions
        }
    
    def answer_battery_question(self):
        """
        Answer: Is the battery life good?
        """
        question = "Is the battery life good?"
        
        # Extract battery-related mentions
        battery_keywords = ['battery', 'backup', 'charge', 'charging', 'power']
        battery_stats = self.get_sentiment_for_feature(battery_keywords)
        
        # Analyze sentiment
        total = battery_stats['total_mentions']
        positive = battery_stats['positive_count']
        negative = battery_stats['negative_count']
        avg_rating = battery_stats['avg_rating']
        
        # Construct answer
        if total == 0:
            answer = "Battery life is not frequently mentioned in the reviews."
            confidence = "Low"
            evidence = []
        elif positive > negative:
            positive_pct = (positive / total) * 100
            answer = f"Yes, the battery life is generally well-received. {positive} out of {total} mentions ({positive_pct:.1f}%) are positive with an average rating of {avg_rating:.2f}/5. "
            
            if avg_rating >= 4.0:
                answer += "Customers are highly satisfied with the battery performance."
            else:
                answer += "However, some users report battery draining issues."
            
            confidence = "High" if total >= 20 else "Medium"
            evidence = battery_stats['mentions']
        else:
            negative_pct = (negative / total) * 100
            answer = f"The battery life receives mixed reviews. {negative} out of {total} mentions ({negative_pct:.1f}%) are negative with an average rating of {avg_rating:.2f}/5. "
            answer += "Several customers report battery draining or short backup time."
            
            confidence = "High" if total >= 20 else "Medium"
            evidence = battery_stats['mentions']
        
        return {
            'question': question,
            'answer': answer,
            'confidence': confidence,
            'supporting_data': {
                'total_mentions': total,
                'positive_mentions': positive,
                'negative_mentions': negative,
                'avg_rating': avg_rating
            },
            'evidence': evidence[:3]
        }
    
    def answer_display_question(self):
        """
        Answer: How is the display quality?
        """
        question = "How is the display quality?"
        
        # Extract display-related mentions
        display_keywords = ['display', 'screen', 'brightness', 'touch']
        display_stats = self.get_sentiment_for_feature(display_keywords)
        
        total = display_stats['total_mentions']
        positive = display_stats['positive_count']
        negative = display_stats['negative_count']
        avg_rating = display_stats['avg_rating']
        
        if total == 0:
            answer = "Display quality is not frequently discussed in the reviews."
            confidence = "Low"
            evidence = []
        elif positive > negative:
            positive_pct = (positive / total) * 100
            answer = f"The display quality is excellent. {positive} out of {total} mentions ({positive_pct:.1f}%) are positive with an average rating of {avg_rating:.2f}/5. "
            
            if 'brightness' in str(display_stats['mentions']).lower():
                answer += "Customers particularly praise the high brightness and large display size (1.8 inches)."
            else:
                answer += "Customers are very satisfied with the screen quality."
            
            confidence = "High"
            evidence = display_stats['mentions']
        else:
            answer = f"The display receives mixed feedback with an average rating of {avg_rating:.2f}/5."
            confidence = "Medium"
            evidence = display_stats['mentions']
        
        return {
            'question': question,
            'answer': answer,
            'confidence': confidence,
            'supporting_data': {
                'total_mentions': total,
                'positive_mentions': positive,
                'negative_mentions': negative,
                'avg_rating': avg_rating
            },
            'evidence': evidence[:3]
        }
    
    def answer_value_question(self):
        """
        Answer: Is it value for money?
        """
        question = "Is it value for money?"
        
        # Extract value-related mentions
        value_keywords = ['value', 'money', 'price', 'worth', 'budget', 'affordable']
        value_stats = self.get_sentiment_for_feature(value_keywords)
        
        # Also check overall sentiment
        if self.sentiment_df is not None and 'sentiment' in self.sentiment_df.columns:
            sentiment_counts = self.sentiment_df['sentiment'].value_counts()
            overall_positive = sentiment_counts.get('positive', 0)
            overall_total = len(self.sentiment_df)
            overall_positive_pct = (overall_positive / overall_total) * 100
        else:
            overall_positive_pct = 0
        
        total = value_stats['total_mentions']
        positive = value_stats['positive_count']
        avg_rating = value_stats['avg_rating']
        
        if total == 0:
            answer = f"While value for money is not explicitly mentioned often, the product has {overall_positive_pct:.1f}% positive sentiment overall, suggesting customer satisfaction."
            confidence = "Medium"
            evidence = []
        else:
            positive_pct = (positive / total) * 100
            answer = f"Yes, it's excellent value for money. {positive} out of {total} mentions ({positive_pct:.1f}%) are positive with an average rating of {avg_rating:.2f}/5. "
            answer += f"'Value for money' is a dominant theme in reviews, with customers praising the affordable price point and feature set. "
            answer += f"Overall product sentiment is {overall_positive_pct:.1f}% positive."
            
            confidence = "High"
            evidence = value_stats['mentions']
        
        return {
            'question': question,
            'answer': answer,
            'confidence': confidence,
            'supporting_data': {
                'total_mentions': total,
                'positive_mentions': positive,
                'avg_rating': avg_rating,
                'overall_positive_pct': overall_positive_pct
            },
            'evidence': evidence[:3]
        }
    
    def answer_calling_question(self):
        """
        Answer: Does the calling feature work well?
        """
        question = "Does the calling feature work well?"
        
        # Extract calling-related mentions
        calling_keywords = ['call', 'calling', 'bluetooth calling', 'phone']
        calling_stats = self.get_sentiment_for_feature(calling_keywords)
        
        total = calling_stats['total_mentions']
        positive = calling_stats['positive_count']
        negative = calling_stats['negative_count']
        avg_rating = calling_stats['avg_rating']
        
        if total == 0:
            answer = "The calling feature is not frequently discussed in reviews."
            confidence = "Low"
            evidence = []
        elif positive > negative:
            positive_pct = (positive / total) * 100
            answer = f"Yes, the calling feature works well. {positive} out of {total} mentions ({positive_pct:.1f}%) are positive with an average rating of {avg_rating:.2f}/5. "
            answer += "Bluetooth calling is functional and customers appreciate this feature for hands-free communication."
            
            confidence = "High" if total >= 15 else "Medium"
            evidence = calling_stats['mentions']
        else:
            negative_pct = (negative / total) * 100
            answer = f"The calling feature receives mixed reviews. {negative} out of {total} mentions ({negative_pct:.1f}%) report issues with an average rating of {avg_rating:.2f}/5."
            
            confidence = "Medium"
            evidence = calling_stats['mentions']
        
        return {
            'question': question,
            'answer': answer,
            'confidence': confidence,
            'supporting_data': {
                'total_mentions': total,
                'positive_mentions': positive,
                'negative_mentions': negative,
                'avg_rating': avg_rating
            },
            'evidence': evidence[:3]
        }
    
    def answer_durability_question(self):
        """
        Answer: Is it durable and well-built?
        """
        question = "Is it durable and well-built?"
        
        # Extract build quality mentions
        quality_keywords = ['quality', 'build', 'durable', 'durability', 'sturdy', 'material']
        quality_stats = self.get_sentiment_for_feature(quality_keywords)
        
        total = quality_stats['total_mentions']
        positive = quality_stats['positive_count']
        negative = quality_stats['negative_count']
        avg_rating = quality_stats['avg_rating']
        
        if total == 0:
            answer = "Build quality and durability are not extensively discussed in the reviews."
            confidence = "Low"
            evidence = []
        elif positive > negative:
            positive_pct = (positive / total) * 100
            answer = f"Yes, the build quality is good. {positive} out of {total} mentions ({positive_pct:.1f}%) are positive with an average rating of {avg_rating:.2f}/5. "
            answer += "Customers are satisfied with the overall quality and construction of the smartwatch."
            
            confidence = "High" if total >= 20 else "Medium"
            evidence = quality_stats['mentions']
        else:
            answer = f"Build quality receives mixed feedback with an average rating of {avg_rating:.2f}/5. "
            answer += f"{negative} out of {total} mentions express concerns about quality."
            
            confidence = "Medium"
            evidence = quality_stats['mentions']
        
        return {
            'question': question,
            'answer': answer,
            'confidence': confidence,
            'supporting_data': {
                'total_mentions': total,
                'positive_mentions': positive,
                'negative_mentions': negative,
                'avg_rating': avg_rating
            },
            'evidence': evidence[:3]
        }
    
    def generate_all_answers(self):
        """
        Generate answers to all predefined questions.
        
        Returns:
            list: List of QA pairs with evidence
        """
        print("\n" + "="*70)
        print("  QUESTION ANSWERING SYSTEM")
        print("="*70)
        
        # Generate answers
        qa_pairs = [
            self.answer_battery_question(),
            self.answer_display_question(),
            self.answer_value_question(),
            self.answer_calling_question(),
            self.answer_durability_question()
        ]
        
        # Print results
        for i, qa in enumerate(qa_pairs, 1):
            print(f"\n{'─'*70}")
            print(f"Question {i}: {qa['question']}")
            print(f"{'─'*70}")
            print(f"\nAnswer: {qa['answer']}")
            print(f"\nConfidence: {qa['confidence']}")
            print(f"\nSupporting Data:")
            for key, value in qa['supporting_data'].items():
                print(f"  - {key}: {value}")
            
            if qa['evidence']:
                print(f"\nSample Evidence:")
                for j, ev in enumerate(qa['evidence'], 1):
                    print(f"  {j}. Rating {ev['rating']}/5: {ev['context'][:100]}...")
        
        return qa_pairs
    
    def save_results(self, qa_pairs, output_dir):
        """
        Save QA results to files.
        
        Args:
            qa_pairs (list): List of QA pairs
            output_dir (str): Output directory
        """
        # Save as JSON
        json_path = os.path.join(output_dir, 'qa_results.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
        print(f"\n✓ QA results saved to: {json_path}")
        
        # Save as CSV
        csv_data = []
        for qa in qa_pairs:
            csv_data.append({
                'question': qa['question'],
                'answer': qa['answer'],
                'confidence': qa['confidence'],
                'total_mentions': qa['supporting_data'].get('total_mentions', 0),
                'positive_mentions': qa['supporting_data'].get('positive_mentions', 0),
                'negative_mentions': qa['supporting_data'].get('negative_mentions', 0),
                'avg_rating': qa['supporting_data'].get('avg_rating', 0)
            })
        
        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(output_dir, 'qa_summary.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"✓ QA summary saved to: {csv_path}")


def main():
    """
    Main execution function.
    """
    import sys
    
    # Load data files
    reviews_file = os.path.join('data', 'reviews_cleaned.csv')
    sentiment_file = os.path.join('phase2', 'sentiment_analysis.csv')
    topics_file = os.path.join('phase2', 'reviews_with_topics.csv')
    ner_file = os.path.join('phase2', 'ner_entities.csv')
    pos_file = os.path.join('phase2', 'pos_tags.csv')
    
    # Check if reviews file exists
    if not os.path.exists(reviews_file):
        print(f"❌ Error: Reviews file not found: {reviews_file}")
        sys.exit(1)
    
    # Load reviews
    print(f"Loading reviews from: {reviews_file}")
    reviews_df = pd.read_csv(reviews_file)
    print(f"✓ Loaded {len(reviews_df)} reviews")
    
    # Load optional files
    sentiment_df = None
    if os.path.exists(sentiment_file):
        sentiment_df = pd.read_csv(sentiment_file)
        print(f"✓ Loaded sentiment analysis results")
    
    topics_df = None
    if os.path.exists(topics_file):
        topics_df = pd.read_csv(topics_file)
        print(f"✓ Loaded topic modeling results")
    
    ner_df = None
    if os.path.exists(ner_file):
        ner_df = pd.read_csv(ner_file)
        print(f"✓ Loaded NER results")
    
    pos_df = None
    if os.path.exists(pos_file):
        pos_df = pd.read_csv(pos_file)
        print(f"✓ Loaded POS tagging results")
    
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
    output_dir = 'phase3'
    os.makedirs(output_dir, exist_ok=True)
    qa_system.save_results(qa_pairs, output_dir)
    
    print("\n" + "="*70)
    print("✅ Question Answering completed successfully!")
    print("="*70)


if __name__ == "__main__":
    main()
