"""
Phase 2 - Vector Semantics Module

This module handles vector representations of words and documents using classical NLP approaches:
- TF-IDF (Term Frequency-Inverse Document Frequency) vectors
- Word co-occurrence vectors
- Cosine similarity for semantic comparisons
- Most similar words/documents
- Semantic clustering

Note: For Word2Vec/GloVe, we use TF-IDF as a classical alternative since gensim 
      has compatibility issues with Python 3.14.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import json
import os
from collections import defaultdict
from typing import List, Dict, Tuple
import pickle


class VectorSemanticsAnalyzer:
    """
    Analyzer for vector-based semantic representations of reviews.
    Implements classical vector semantics using TF-IDF and co-occurrence.
    """
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.tfidf_matrix = None
        self.count_matrix = None
        self.feature_names = None
        self.documents = []
        self.svd_model = None
        self.word_vectors = None
        
    def build_tfidf_vectors(self, texts: List[str], 
                           max_features: int = 1000,
                           min_df: int = 1,
                           max_df: float = 0.95,
                           ngram_range: Tuple[int, int] = (1, 2)) -> np.ndarray:
        """
        Build TF-IDF vectors for documents.
        
        Args:
            texts: List of text documents (reviews)
            max_features: Maximum number of features to extract
            min_df: Minimum document frequency
            max_df: Maximum document frequency (as fraction)
            ngram_range: Range of n-grams to extract (1,2) = unigrams + bigrams
            
        Returns:
            TF-IDF matrix (documents x features)
        """
        print(f"\n{'='*70}")
        print(f"Building TF-IDF Vectors")
        print(f"{'='*70}")
        
        self.documents = texts
        
        # Initialize TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            stop_words='english',
            lowercase=True,
            norm='l2'  # L2 normalization
        )
        
        # Fit and transform
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        self.feature_names = self.tfidf_vectorizer.get_feature_names_out()
        
        print(f"✓ TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        print(f"✓ Vocabulary size: {len(self.feature_names)}")
        print(f"✓ Sparsity: {(1.0 - self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])) * 100:.2f}%")
        
        return self.tfidf_matrix
    
    def build_count_vectors(self, texts: List[str],
                           max_features: int = 1000,
                           min_df: int = 1,
                           max_df: float = 0.95) -> np.ndarray:
        """
        Build count-based vectors for documents (for co-occurrence).
        
        Args:
            texts: List of text documents
            max_features: Maximum number of features
            min_df: Minimum document frequency
            max_df: Maximum document frequency
            
        Returns:
            Count matrix (documents x features)
        """
        print(f"\nBuilding Count Vectors for Co-occurrence Analysis...")
        
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            stop_words='english',
            lowercase=True
        )
        
        self.count_matrix = self.count_vectorizer.fit_transform(texts)
        
        print(f"✓ Count matrix shape: {self.count_matrix.shape}")
        
        return self.count_matrix
    
    def build_word_vectors_svd(self, n_components: int = 100) -> np.ndarray:
        """
        Build word vectors using SVD/LSA dimensionality reduction on TF-IDF matrix.
        This provides a classical alternative to Word2Vec embeddings.
        
        Args:
            n_components: Number of latent dimensions
            
        Returns:
            Word vectors matrix (vocabulary x n_components)
        """
        print(f"\nBuilding Word Vectors using SVD (LSA)...")
        
        if self.tfidf_matrix is None:
            raise ValueError("Must build TF-IDF vectors first")
        
        # Apply SVD to reduce dimensionality
        # This creates dense word vectors similar to Word2Vec
        n_components = min(n_components, min(self.tfidf_matrix.shape) - 1)
        self.svd_model = TruncatedSVD(n_components=n_components, random_state=42)
        
        # Transform documents to lower-dimensional space
        doc_vectors = self.svd_model.fit_transform(self.tfidf_matrix)
        
        # Get word vectors by transforming the vocabulary
        # Create a matrix where each row is a word and columns are TF-IDF values
        word_tfidf = self.tfidf_vectorizer.transform(self.feature_names.tolist())
        self.word_vectors = self.svd_model.transform(word_tfidf)
        
        # Normalize word vectors
        self.word_vectors = normalize(self.word_vectors)
        
        print(f"✓ Word vectors shape: {self.word_vectors.shape}")
        print(f"✓ Explained variance ratio: {self.svd_model.explained_variance_ratio_.sum():.4f}")
        
        return self.word_vectors
    
    def get_top_tfidf_features(self, doc_idx: int, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top TF-IDF features for a specific document.
        
        Args:
            doc_idx: Document index
            top_n: Number of top features to return
            
        Returns:
            List of (feature, score) tuples
        """
        if self.tfidf_matrix is None:
            raise ValueError("Must build TF-IDF vectors first")
        
        # Get TF-IDF scores for this document
        doc_vector = self.tfidf_matrix[doc_idx].toarray().flatten()
        
        # Get top features
        top_indices = doc_vector.argsort()[-top_n:][::-1]
        top_features = [(self.feature_names[i], doc_vector[i]) 
                       for i in top_indices if doc_vector[i] > 0]
        
        return top_features
    
    def get_overall_top_tfidf_features(self, top_n: int = 20) -> List[Tuple[str, float]]:
        """
        Get top TF-IDF features across all documents.
        
        Args:
            top_n: Number of top features
            
        Returns:
            List of (feature, avg_score) tuples
        """
        if self.tfidf_matrix is None:
            raise ValueError("Must build TF-IDF vectors first")
        
        # Calculate average TF-IDF score for each feature
        avg_scores = self.tfidf_matrix.mean(axis=0).A1
        
        # Get top features
        top_indices = avg_scores.argsort()[-top_n:][::-1]
        top_features = [(self.feature_names[i], avg_scores[i]) 
                       for i in top_indices]
        
        return top_features
    
    def find_similar_documents(self, doc_idx: int, top_n: int = 5) -> List[Tuple[int, float]]:
        """
        Find most similar documents using cosine similarity.
        
        Args:
            doc_idx: Index of query document
            top_n: Number of similar documents to return
            
        Returns:
            List of (doc_index, similarity_score) tuples
        """
        if self.tfidf_matrix is None:
            raise ValueError("Must build TF-IDF vectors first")
        
        # Calculate cosine similarity
        doc_vector = self.tfidf_matrix[doc_idx]
        similarities = cosine_similarity(doc_vector, self.tfidf_matrix).flatten()
        
        # Get top similar (excluding the document itself)
        similar_indices = similarities.argsort()[-top_n-1:-1][::-1]
        similar_docs = [(int(i), float(similarities[i])) for i in similar_indices]
        
        return similar_docs
    
    def find_similar_words(self, word: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Find most similar words using word vectors.
        
        Args:
            word: Query word
            top_n: Number of similar words to return
            
        Returns:
            List of (word, similarity_score) tuples
        """
        if self.word_vectors is None:
            raise ValueError("Must build word vectors first")
        
        # Get word index
        word = word.lower()
        try:
            word_idx = list(self.feature_names).index(word)
        except ValueError:
            print(f"Warning: '{word}' not found in vocabulary")
            return []
        
        # Calculate cosine similarity
        word_vec = self.word_vectors[word_idx].reshape(1, -1)
        similarities = cosine_similarity(word_vec, self.word_vectors).flatten()
        
        # Get top similar (excluding the word itself)
        similar_indices = similarities.argsort()[-top_n-1:-1][::-1]
        similar_words = [(self.feature_names[i], float(similarities[i])) 
                        for i in similar_indices]
        
        return similar_words
    
    def compute_word_analogy(self, word_a: str, word_b: str, word_c: str, 
                            top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Compute word analogies: word_a is to word_b as word_c is to ?
        Example: "good" is to "better" as "bad" is to "worse"
        
        Args:
            word_a, word_b, word_c: Words for analogy
            top_n: Number of results to return
            
        Returns:
            List of (word, score) tuples
        """
        if self.word_vectors is None:
            raise ValueError("Must build word vectors first")
        
        # Get word indices
        try:
            idx_a = list(self.feature_names).index(word_a.lower())
            idx_b = list(self.feature_names).index(word_b.lower())
            idx_c = list(self.feature_names).index(word_c.lower())
        except ValueError as e:
            print(f"Warning: Word not found in vocabulary: {e}")
            return []
        
        # Compute analogy: vec(word_b) - vec(word_a) + vec(word_c)
        target_vec = (self.word_vectors[idx_b] - self.word_vectors[idx_a] + 
                     self.word_vectors[idx_c]).reshape(1, -1)
        
        # Find most similar
        similarities = cosine_similarity(target_vec, self.word_vectors).flatten()
        
        # Exclude input words
        similarities[idx_a] = -1
        similarities[idx_b] = -1
        similarities[idx_c] = -1
        
        # Get top results
        top_indices = similarities.argsort()[-top_n:][::-1]
        results = [(self.feature_names[i], float(similarities[i])) 
                  for i in top_indices]
        
        return results
    
    def analyze_semantic_fields(self, seed_words: List[str], 
                                top_n: int = 15) -> Dict[str, List[Tuple[str, float]]]:
        """
        Analyze semantic fields around seed words.
        
        Args:
            seed_words: List of seed words to analyze
            top_n: Number of related words per seed
            
        Returns:
            Dictionary mapping seed words to related words
        """
        results = {}
        
        print(f"\n{'='*70}")
        print(f"Analyzing Semantic Fields")
        print(f"{'='*70}")
        
        for seed in seed_words:
            similar = self.find_similar_words(seed, top_n=top_n)
            if similar:
                results[seed] = similar
                print(f"\nSemantic field for '{seed}':")
                for word, score in similar[:5]:
                    print(f"  • {word}: {score:.4f}")
        
        return results
    
    def process_reviews(self, input_file: str, output_dir: str = 'data') -> Dict:
        """
        Process reviews and generate vector semantic analysis.
        
        Args:
            input_file: Path to cleaned reviews CSV
            output_dir: Directory to save output files
            
        Returns:
            Dictionary with analysis results
        """
        print(f"\n{'='*70}")
        print(f"PHASE 2: Vector Semantics Analysis")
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
        
        # Build TF-IDF vectors
        self.build_tfidf_vectors(texts, max_features=500, ngram_range=(1, 2))
        
        # Build word vectors using SVD
        self.build_word_vectors_svd(n_components=50)
        
        # Get overall top TF-IDF features
        print(f"\n{'='*70}")
        print(f"Top TF-IDF Features (Most Important Terms)")
        print(f"{'='*70}")
        top_features = self.get_overall_top_tfidf_features(top_n=20)
        for i, (feature, score) in enumerate(top_features, 1):
            print(f"{i:2d}. {feature:20s} (score: {score:.4f})")
        
        # Analyze semantic fields for product-related terms
        seed_words = ['watch', 'battery', 'screen', 'quality', 'good', 
                     'bad', 'price', 'design', 'feature']
        semantic_fields = self.analyze_semantic_fields(seed_words, top_n=10)
        
        # Find document clusters (similar reviews)
        print(f"\n{'='*70}")
        print(f"Document Similarity Analysis")
        print(f"{'='*70}")
        
        sample_docs = min(5, len(texts))
        similarity_results = []
        
        for i in range(sample_docs):
            similar_docs = self.find_similar_documents(i, top_n=3)
            similarity_results.append({
                'doc_index': i,
                'text_preview': texts[i][:100] + '...',
                'similar_documents': similar_docs
            })
            
            print(f"\nDocument {i}: '{texts[i][:80]}...'")
            print(f"  Most similar documents:")
            for idx, sim in similar_docs:
                print(f"    • Doc {idx} (similarity: {sim:.4f}): '{texts[idx][:60]}...'")
        
        # Word analogies (if enough vocabulary)
        print(f"\n{'='*70}")
        print(f"Word Analogy Examples")
        print(f"{'='*70}")
        
        analogy_results = []
        analogies_to_test = [
            ('good', 'better', 'bad'),
            ('watch', 'watches', 'battery'),
            ('big', 'bigger', 'small')
        ]
        
        for word_a, word_b, word_c in analogies_to_test:
            results = self.compute_word_analogy(word_a, word_b, word_c, top_n=3)
            if results:
                analogy_results.append({
                    'query': f"'{word_a}' : '{word_b}' :: '{word_c}' : ?",
                    'results': results
                })
                print(f"\n'{word_a}' is to '{word_b}' as '{word_c}' is to:")
                for word, score in results[:3]:
                    print(f"  • {word} (score: {score:.4f})")
        
        # Compile results
        results = {
            'tfidf_matrix_shape': self.tfidf_matrix.shape,
            'vocabulary_size': len(self.feature_names),
            'word_vector_dimensions': self.word_vectors.shape[1] if self.word_vectors is not None else 0,
            'top_tfidf_features': [(feat, float(score)) for feat, score in top_features],
            'semantic_fields': {word: [(w, float(s)) for w, s in similar] 
                               for word, similar in semantic_fields.items()},
            'document_similarities': similarity_results,
            'word_analogies': analogy_results,
            'explained_variance': float(self.svd_model.explained_variance_ratio_.sum()) if self.svd_model else 0
        }
        
        # Save results
        os.makedirs(output_dir, exist_ok=True)
        
        # Save as JSON
        output_json = os.path.join(output_dir, 'vector_semantics.json')
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Results saved to: {output_json}")
        
        # Save TF-IDF matrix and vectorizer
        output_tfidf = os.path.join(output_dir, 'tfidf_matrix.pkl')
        with open(output_tfidf, 'wb') as f:
            pickle.dump({
                'matrix': self.tfidf_matrix,
                'vectorizer': self.tfidf_vectorizer,
                'feature_names': self.feature_names
            }, f)
        print(f"✓ TF-IDF data saved to: {output_tfidf}")
        
        # Save word vectors
        if self.word_vectors is not None:
            output_vectors = os.path.join(output_dir, 'word_vectors.pkl')
            with open(output_vectors, 'wb') as f:
                pickle.dump({
                    'vectors': self.word_vectors,
                    'vocabulary': self.feature_names,
                    'svd_model': self.svd_model
                }, f)
            print(f"✓ Word vectors saved to: {output_vectors}")
        
        # Create summary CSV
        summary_data = {
            'Metric': [
                'Total Documents',
                'Vocabulary Size',
                'TF-IDF Matrix Shape',
                'Word Vector Dimensions',
                'Explained Variance Ratio',
                'Matrix Sparsity (%)'
            ],
            'Value': [
                len(texts),
                len(self.feature_names),
                f"{self.tfidf_matrix.shape[0]} x {self.tfidf_matrix.shape[1]}",
                self.word_vectors.shape[1] if self.word_vectors is not None else 'N/A',
                f"{self.svd_model.explained_variance_ratio_.sum():.4f}" if self.svd_model else 'N/A',
                f"{(1.0 - self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])) * 100:.2f}"
            ]
        }
        
        summary_df = pd.DataFrame(summary_data)
        output_csv = os.path.join(output_dir, 'vector_semantics_summary.csv')
        summary_df.to_csv(output_csv, index=False)
        print(f"✓ Summary saved to: {output_csv}")
        
        print(f"\n{'='*70}")
        print(f"Vector Semantics Analysis Complete!")
        print(f"{'='*70}\n")
        
        return results


def main():
    """Main execution function."""
    analyzer = VectorSemanticsAnalyzer()
    
    # Process reviews
    input_file = 'data/reviews_cleaned.csv'
    
    if not os.path.exists(input_file):
        print(f"Error: Input file not found: {input_file}")
        print("Please run Phase 1 first to generate cleaned reviews.")
        return
    
    results = analyzer.process_reviews(input_file)
    
    print("\nVector Semantics Analysis completed successfully!")
    print(f"- Analyzed {results['vocabulary_size']} unique terms")
    print(f"- Generated {results['word_vector_dimensions']}-dimensional word vectors")
    print(f"- Explained variance: {results['explained_variance']:.2%}")


if __name__ == "__main__":
    main()
