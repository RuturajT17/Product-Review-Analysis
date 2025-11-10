"""
Phase 2 - Topic Modeling Module

This module implements Latent Semantic Analysis (LSA) for topic modeling.
LSA identifies underlying themes/topics in product reviews using SVD.

Classical NLP approach (no Transformers).
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.preprocessing import normalize
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class TopicModeler:
    """
    Topic modeling using Latent Semantic Analysis (LSA).
    Identifies underlying topics/themes in product reviews.
    """
    
    def __init__(self, n_topics: int = 5):
        """
        Initialize topic modeler.
        
        Args:
            n_topics: Number of topics to extract
        """
        self.n_topics = n_topics
        self.vectorizer = None
        self.lsa_model = None
        self.nmf_model = None
        self.tfidf_matrix = None
        self.feature_names = None
        self.doc_topic_matrix = None
        
    def fit_lsa(self, texts: List[str], 
                max_features: int = 1000,
                min_df: int = 2,
                max_df: float = 0.95) -> np.ndarray:
        """
        Fit LSA topic model on texts.
        
        Args:
            texts: List of text documents
            max_features: Maximum vocabulary size
            min_df: Minimum document frequency
            max_df: Maximum document frequency
            
        Returns:
            Document-topic matrix (documents x topics)
        """
        print(f"\n{'='*70}")
        print(f"Fitting LSA Topic Model (n_topics={self.n_topics})")
        print(f"{'='*70}")
        
        # Create TF-IDF matrix
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )
        
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        print(f"✓ TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        print(f"✓ Vocabulary size: {len(self.feature_names)}")
        
        # Fit LSA using TruncatedSVD
        self.lsa_model = TruncatedSVD(
            n_components=self.n_topics,
            random_state=42
        )
        
        self.doc_topic_matrix = self.lsa_model.fit_transform(self.tfidf_matrix)
        
        # LSA can produce negative values - make them positive for proper interpretation
        # Shift values to be non-negative
        self.doc_topic_matrix = np.abs(self.doc_topic_matrix)
        
        # Normalize document-topic matrix to probabilities
        self.doc_topic_matrix = normalize(self.doc_topic_matrix, norm='l1', axis=1)
        
        print(f"✓ LSA model fitted successfully")
        print(f"✓ Explained variance: {self.lsa_model.explained_variance_ratio_.sum():.4f}")
        
        return self.doc_topic_matrix
    
    def fit_nmf(self, texts: List[str],
                max_features: int = 1000,
                min_df: int = 2,
                max_df: float = 0.95) -> np.ndarray:
        """
        Fit NMF (Non-negative Matrix Factorization) topic model.
        Alternative to LSA with non-negative constraints.
        
        Args:
            texts: List of text documents
            max_features: Maximum vocabulary size
            min_df: Minimum document frequency
            max_df: Maximum document frequency
            
        Returns:
            Document-topic matrix
        """
        print(f"\n{'='*70}")
        print(f"Fitting NMF Topic Model (n_topics={self.n_topics})")
        print(f"{'='*70}")
        
        # For NMF, we need non-negative data
        if self.tfidf_matrix is None:
            vectorizer = TfidfVectorizer(
                max_features=max_features,
                min_df=min_df,
                max_df=max_df,
                stop_words='english',
                lowercase=True
            )
            matrix = vectorizer.fit_transform(texts)
        else:
            matrix = self.tfidf_matrix
        
        # Fit NMF
        self.nmf_model = NMF(
            n_components=self.n_topics,
            random_state=42,
            max_iter=200
        )
        
        nmf_doc_topic = self.nmf_model.fit_transform(matrix)
        
        # Normalize
        nmf_doc_topic = normalize(nmf_doc_topic, norm='l1', axis=1)
        
        print(f"✓ NMF model fitted successfully")
        print(f"✓ Reconstruction error: {self.nmf_model.reconstruction_err_:.4f}")
        
        return nmf_doc_topic
    
    def get_top_words_per_topic(self, n_words: int = 10, 
                                model_type: str = 'lsa') -> List[List[Tuple[str, float]]]:
        """
        Get top words for each topic.
        
        Args:
            n_words: Number of top words per topic
            model_type: 'lsa' or 'nmf'
            
        Returns:
            List of topics, each containing list of (word, weight) tuples
        """
        if model_type == 'lsa':
            if self.lsa_model is None:
                raise ValueError("LSA model not fitted yet")
            components = self.lsa_model.components_
        elif model_type == 'nmf':
            if self.nmf_model is None:
                raise ValueError("NMF model not fitted yet")
            components = self.nmf_model.components_
        else:
            raise ValueError("model_type must be 'lsa' or 'nmf'")
        
        topics = []
        
        for topic_idx, topic in enumerate(components):
            # Get top word indices
            top_indices = topic.argsort()[-n_words:][::-1]
            top_words = [(self.feature_names[i], float(topic[i])) 
                        for i in top_indices]
            topics.append(top_words)
        
        return topics
    
    def display_topics(self, n_words: int = 10, model_type: str = 'lsa'):
        """
        Display topics in a readable format.
        
        Args:
            n_words: Number of words to display per topic
            model_type: 'lsa' or 'nmf'
        """
        print(f"\n{'='*70}")
        print(f"Top {n_words} Words Per Topic ({model_type.upper()})")
        print(f"{'='*70}")
        
        topics = self.get_top_words_per_topic(n_words, model_type)
        
        for topic_idx, words in enumerate(topics):
            print(f"\nTopic {topic_idx + 1}:")
            for rank, (word, weight) in enumerate(words, 1):
                print(f"  {rank:2d}. {word:20s} (weight: {weight:7.4f})")
    
    def get_document_topic_distribution(self, doc_idx: int) -> List[Tuple[int, float]]:
        """
        Get topic distribution for a specific document.
        
        Args:
            doc_idx: Document index
            
        Returns:
            List of (topic_id, probability) tuples
        """
        if self.doc_topic_matrix is None:
            raise ValueError("Model not fitted yet")
        
        doc_topics = self.doc_topic_matrix[doc_idx]
        
        # Sort by probability
        topic_probs = [(int(i), float(prob)) for i, prob in enumerate(doc_topics)]
        topic_probs.sort(key=lambda x: x[1], reverse=True)
        
        return topic_probs
    
    def get_top_documents_per_topic(self, n_docs: int = 5) -> Dict[int, List[int]]:
        """
        Get top documents for each topic.
        
        Args:
            n_docs: Number of documents per topic
            
        Returns:
            Dictionary mapping topic_id to list of document indices
        """
        if self.doc_topic_matrix is None:
            raise ValueError("Model not fitted yet")
        
        topic_docs = {}
        
        for topic_idx in range(self.n_topics):
            # Get documents sorted by relevance to this topic
            topic_scores = self.doc_topic_matrix[:, topic_idx]
            top_doc_indices = topic_scores.argsort()[-n_docs:][::-1]
            topic_docs[topic_idx] = [int(idx) for idx in top_doc_indices]
        
        return topic_docs
    
    def assign_primary_topic(self, texts: List[str]) -> List[int]:
        """
        Assign primary topic to each document.
        
        Args:
            texts: List of text documents
            
        Returns:
            List of primary topic IDs for each document
        """
        if self.doc_topic_matrix is None:
            raise ValueError("Model not fitted yet")
        
        # Get topic with highest probability for each document
        primary_topics = self.doc_topic_matrix.argmax(axis=1)
        
        return primary_topics.tolist()
    
    def visualize_topics(self, output_dir: str = 'data'):
        """
        Create visualizations of topics.
        
        Args:
            output_dir: Directory to save plots
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Topic distribution across documents
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Heatmap of document-topic matrix
        sns.heatmap(self.doc_topic_matrix.T, 
                   cmap='YlOrRd', 
                   cbar_kws={'label': 'Topic Probability'},
                   ax=axes[0])
        axes[0].set_xlabel('Document Index')
        axes[0].set_ylabel('Topic ID')
        axes[0].set_title('Document-Topic Distribution Heatmap')
        
        # Topic prevalence (average across documents)
        topic_prevalence = self.doc_topic_matrix.mean(axis=0)
        axes[1].bar(range(self.n_topics), topic_prevalence, color='steelblue')
        axes[1].set_xlabel('Topic ID')
        axes[1].set_ylabel('Average Probability')
        axes[1].set_title('Topic Prevalence Across Corpus')
        axes[1].set_xticks(range(self.n_topics))
        axes[1].set_xticklabels([f'Topic {i+1}' for i in range(self.n_topics)])
        
        plt.tight_layout()
        output_path = os.path.join(output_dir, 'topic_distribution.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Topic distribution plot saved to: {output_path}")
        plt.close()
        
        # 2. Explained variance (for LSA)
        if self.lsa_model is not None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            
            variance_ratios = self.lsa_model.explained_variance_ratio_
            cumulative_variance = np.cumsum(variance_ratios)
            
            x = range(1, len(variance_ratios) + 1)
            ax.bar(x, variance_ratios, alpha=0.7, label='Individual', color='steelblue')
            ax.plot(x, cumulative_variance, 'r-o', label='Cumulative', linewidth=2)
            
            ax.set_xlabel('Topic Number')
            ax.set_ylabel('Explained Variance Ratio')
            ax.set_title('LSA Topic Explained Variance')
            ax.legend()
            ax.grid(alpha=0.3)
            
            plt.tight_layout()
            output_path = os.path.join(output_dir, 'topic_variance.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"✓ Topic variance plot saved to: {output_path}")
            plt.close()
    
    def process_reviews(self, input_file: str, output_dir: str = 'data') -> Dict:
        """
        Process reviews and perform topic modeling.
        
        Args:
            input_file: Path to cleaned reviews CSV
            output_dir: Directory to save output files
            
        Returns:
            Dictionary with topic modeling results
        """
        print(f"\n{'='*70}")
        print(f"PHASE 2: Topic Modeling with LSA")
        print(f"{'='*70}")
        
        # Load data
        print(f"\nLoading reviews from: {input_file}")
        df = pd.read_csv(input_file)
        
        if 'cleaned_text' in df.columns:
            texts = df['cleaned_text'].astype(str).tolist()
        elif 'normalized_text' in df.columns:
            texts = df['normalized_text'].astype(str).tolist()
        else:
            raise ValueError("No cleaned/normalized text column found")
        
        print(f"✓ Loaded {len(texts)} reviews")
        
        # Fit LSA model
        self.fit_lsa(texts, max_features=500, min_df=1)
        
        # Display topics
        self.display_topics(n_words=10, model_type='lsa')
        
        # Get topic assignments
        primary_topics = self.assign_primary_topic(texts)
        
        # Count documents per topic
        topic_counts = pd.Series(primary_topics).value_counts().sort_index()
        
        print(f"\n{'='*70}")
        print(f"Document Distribution Across Topics")
        print(f"{'='*70}")
        for topic_id, count in topic_counts.items():
            print(f"Topic {topic_id + 1}: {count} documents ({count/len(texts)*100:.1f}%)")
        
        # Get top documents per topic
        print(f"\n{'='*70}")
        print(f"Sample Documents Per Topic")
        print(f"{'='*70}")
        
        top_docs_per_topic = self.get_top_documents_per_topic(n_docs=3)
        topic_examples = {}
        
        for topic_id, doc_indices in top_docs_per_topic.items():
            print(f"\nTopic {topic_id + 1}:")
            topic_examples[topic_id] = []
            
            for rank, doc_idx in enumerate(doc_indices, 1):
                text_preview = texts[doc_idx][:100] + '...'
                topic_dist = self.get_document_topic_distribution(doc_idx)
                main_topic_prob = topic_dist[0][1]
                
                topic_examples[topic_id].append({
                    'doc_index': int(doc_idx),
                    'text': texts[doc_idx],
                    'text_preview': text_preview,
                    'topic_probability': float(main_topic_prob)
                })
                
                print(f"  {rank}. (Doc {doc_idx}, prob={main_topic_prob:.3f}): {text_preview}")
        
        # Create visualizations
        self.visualize_topics(output_dir)
        
        # Compile results
        lsa_topics = self.get_top_words_per_topic(n_words=15, model_type='lsa')
        
        # Convert primary_topics to numpy array for easier comparison
        primary_topics_array = np.array(primary_topics)
        
        results = {
            'n_topics': self.n_topics,
            'n_documents': len(texts),
            'vocabulary_size': len(self.feature_names),
            'explained_variance': float(self.lsa_model.explained_variance_ratio_.sum()),
            'explained_variance_per_topic': self.lsa_model.explained_variance_ratio_.tolist(),
            'topics': {
                f'topic_{i+1}': {
                    'id': i,
                    'top_words': words,
                    'prevalence': float(self.doc_topic_matrix[:, i].mean()),
                    'document_count': int((primary_topics_array == i).sum()),
                    'example_documents': topic_examples.get(i, [])
                }
                for i, words in enumerate(lsa_topics)
            },
            'document_topics': [
                {
                    'doc_index': i,
                    'primary_topic': int(primary_topics[i]),
                    'topic_distribution': [float(p) for p in self.doc_topic_matrix[i]]
                }
                for i in range(len(texts))
            ]
        }
        
        # Save results
        os.makedirs(output_dir, exist_ok=True)
        
        # Save as JSON
        output_json = os.path.join(output_dir, 'topics.json')
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Results saved to: {output_json}")
        
        # Save summary CSV
        topic_summary = []
        for topic_id, topic_data in results['topics'].items():
            top_5_words = [word for word, _ in topic_data['top_words'][:5]]
            topic_summary.append({
                'Topic ID': topic_id,
                'Top 5 Words': ', '.join(top_5_words),
                'Prevalence': f"{topic_data['prevalence']:.4f}",
                'Document Count': topic_data['document_count'],
                'Percentage': f"{topic_data['document_count']/len(texts)*100:.1f}%"
            })
        
        summary_df = pd.DataFrame(topic_summary)
        output_csv = os.path.join(output_dir, 'topics_summary.csv')
        summary_df.to_csv(output_csv, index=False)
        print(f"✓ Summary saved to: {output_csv}")
        
        # Save document-topic assignments
        doc_topics_df = df.copy()
        doc_topics_df['primary_topic'] = primary_topics
        doc_topics_df['primary_topic_name'] = [f'Topic_{t+1}' for t in primary_topics]
        
        # Add topic probabilities
        for i in range(self.n_topics):
            doc_topics_df[f'topic_{i+1}_prob'] = self.doc_topic_matrix[:, i]
        
        output_docs = os.path.join(output_dir, 'reviews_with_topics.csv')
        doc_topics_df.to_csv(output_docs, index=False)
        print(f"✓ Reviews with topic assignments saved to: {output_docs}")
        
        print(f"\n{'='*70}")
        print(f"Topic Modeling Complete!")
        print(f"{'='*70}\n")
        
        return results


def main():
    """Main execution function."""
    # Initialize topic modeler
    modeler = TopicModeler(n_topics=5)
    
    # Process reviews
    input_file = 'data/reviews_cleaned.csv'
    
    if not os.path.exists(input_file):
        print(f"Error: Input file not found: {input_file}")
        print("Please run Phase 1 first to generate cleaned reviews.")
        return
    
    results = modeler.process_reviews(input_file)
    
    print("\nTopic Modeling completed successfully!")
    print(f"- Identified {results['n_topics']} topics")
    print(f"- Explained variance: {results['explained_variance']:.2%}")
    print(f"- Analyzed {results['n_documents']} documents")


if __name__ == "__main__":
    main()
