"""
Review Summarization using Similarity Index
Extracts representative reviews by clustering similar reviews based on vector similarity.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import pickle
import os


class ReviewSummarizer:
    """
    Summarizes reviews by finding representative reviews from similarity clusters.
    """
    
    def __init__(self, n_clusters=5):
        """
        Initialize the review summarizer.
        
        Args:
            n_clusters (int): Number of clusters to create
        """
        self.n_clusters = n_clusters
        self.vectorizer = None
        self.tfidf_matrix = None
        self.similarity_matrix = None
        self.clusters = None
        self.cluster_labels = None
        
    def vectorize_reviews(self, reviews):
        """
        Convert reviews to TF-IDF vectors.
        
        Args:
            reviews (list): List of review texts
            
        Returns:
            sparse matrix: TF-IDF matrix
        """
        print("\nVectorizing reviews using TF-IDF...")
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2),
            stop_words='english'
        )
        
        # Fit and transform
        self.tfidf_matrix = self.vectorizer.fit_transform(reviews)
        
        print(f"✓ TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        print(f"✓ Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
        return self.tfidf_matrix
    
    def calculate_similarity(self):
        """
        Calculate pairwise cosine similarity between all reviews.
        
        Returns:
            numpy.ndarray: Similarity matrix
        """
        print("\nCalculating pairwise cosine similarity...")
        
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        
        print(f"✓ Similarity matrix shape: {self.similarity_matrix.shape}")
        print(f"✓ Average similarity: {self.similarity_matrix.mean():.4f}")
        print(f"✓ Max similarity: {self.similarity_matrix.max():.4f}")
        print(f"✓ Min similarity: {self.similarity_matrix.min():.4f}")
        
        return self.similarity_matrix
    
    def cluster_reviews(self):
        """
        Cluster reviews using K-Means based on TF-IDF vectors.
        
        Returns:
            numpy.ndarray: Cluster labels for each review
        """
        print(f"\nClustering reviews into {self.n_clusters} clusters...")
        
        # Apply K-Means clustering
        kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10,
            max_iter=300
        )
        
        self.cluster_labels = kmeans.fit_predict(self.tfidf_matrix)
        self.clusters = kmeans
        
        # Print cluster distribution
        unique, counts = np.unique(self.cluster_labels, return_counts=True)
        print("\nCluster distribution:")
        for cluster_id, count in zip(unique, counts):
            print(f"  Cluster {cluster_id}: {count} reviews ({count/len(self.cluster_labels)*100:.1f}%)")
        
        return self.cluster_labels
    
    def find_representative_reviews(self, reviews_df, top_n=5):
        """
        Find the most representative reviews from each cluster.
        
        Args:
            reviews_df (pd.DataFrame): DataFrame with reviews
            top_n (int): Number of representative reviews to extract per cluster
            
        Returns:
            dict: Dictionary mapping cluster IDs to representative reviews
        """
        print(f"\nFinding top {top_n} representative reviews per cluster...")
        
        representative_reviews = {}
        
        for cluster_id in range(self.n_clusters):
            # Get indices of reviews in this cluster
            cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            # Get cluster center
            cluster_center = self.clusters.cluster_centers_[cluster_id]
            
            # Calculate similarity of each review in cluster to cluster center
            cluster_tfidf = self.tfidf_matrix[cluster_indices]
            similarities_to_center = cosine_similarity(
                cluster_tfidf,
                cluster_center.reshape(1, -1)
            ).flatten()
            
            # Get top N most similar reviews to cluster center
            top_indices_in_cluster = np.argsort(similarities_to_center)[-top_n:][::-1]
            top_review_indices = cluster_indices[top_indices_in_cluster]
            
            # Extract representative reviews
            cluster_reviews = []
            for idx in top_review_indices:
                review_data = {
                    'index': int(idx),
                    'comment': str(reviews_df.iloc[idx]['comment']),
                    'cleaned_text': str(reviews_df.iloc[idx]['cleaned_text']),
                    'rating': int(reviews_df.iloc[idx]['rating']),
                    'similarity_to_center': float(similarities_to_center[np.where(cluster_indices == idx)[0][0]]),
                    'avg_similarity_in_cluster': float(self.similarity_matrix[idx, cluster_indices].mean())
                }
                cluster_reviews.append(review_data)
            
            representative_reviews[int(cluster_id)] = cluster_reviews
        
        return representative_reviews
    
    def get_cluster_themes(self, cluster_id, top_n=10):
        """
        Extract top keywords/features for a cluster.
        
        Args:
            cluster_id (int): Cluster ID
            top_n (int): Number of top features to extract
            
        Returns:
            list: Top features for the cluster
        """
        # Get cluster center
        cluster_center = self.clusters.cluster_centers_[cluster_id]
        
        # Get top feature indices
        top_indices = np.argsort(cluster_center)[-top_n:][::-1]
        
        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()
        top_features = [feature_names[i] for i in top_indices]
        top_scores = [cluster_center[i] for i in top_indices]
        
        return list(zip(top_features, top_scores))
    
    def analyze_clusters(self, reviews_df):
        """
        Analyze all clusters and extract themes.
        
        Args:
            reviews_df (pd.DataFrame): DataFrame with reviews
            
        Returns:
            dict: Cluster analysis results
        """
        print("\n" + "="*70)
        print("  CLUSTER ANALYSIS")
        print("="*70)
        
        cluster_analysis = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            # Get cluster statistics
            cluster_reviews = reviews_df.iloc[cluster_indices]
            avg_rating = float(cluster_reviews['rating'].mean())
            
            # Get themes
            themes = [(str(t[0]), float(t[1])) for t in self.get_cluster_themes(cluster_id, top_n=10)]
            
            # Get sentiment distribution if available
            sentiment_dist = {}
            if 'sentiment' in cluster_reviews.columns:
                sentiment_counts = cluster_reviews['sentiment'].value_counts()
                sentiment_dist = sentiment_counts.to_dict()
            
            cluster_analysis[cluster_id] = {
                'size': int(len(cluster_indices)),
                'percentage': float(len(cluster_indices) / len(reviews_df) * 100),
                'avg_rating': float(avg_rating),
                'themes': themes,
                'sentiment_distribution': {str(k): int(v) for k, v in sentiment_dist.items()}
            }
            
            print(f"\nCluster {cluster_id} ({len(cluster_indices)} reviews, {len(cluster_indices)/len(reviews_df)*100:.1f}%):")
            print(f"  Average Rating: {avg_rating:.2f}/5")
            print(f"  Top Themes: {', '.join([t[0] for t in themes[:5]])}")
            if sentiment_dist:
                print(f"  Sentiment: {sentiment_dist}")
        
        return cluster_analysis
    
    def summarize_reviews(self, reviews_df, representative_per_cluster=3):
        """
        Complete pipeline to summarize reviews.
        
        Args:
            reviews_df (pd.DataFrame): DataFrame with reviews
            representative_per_cluster (int): Number of representative reviews per cluster
            
        Returns:
            dict: Summary results
        """
        print("\n" + "="*70)
        print("  REVIEW SUMMARIZATION USING SIMILARITY INDEX")
        print("="*70)
        
        # Extract review texts
        if 'cleaned_text' in reviews_df.columns:
            review_texts = reviews_df['cleaned_text'].fillna('').tolist()
        else:
            review_texts = reviews_df['comment'].fillna('').tolist()
        
        # Step 1: Vectorize reviews
        self.vectorize_reviews(review_texts)
        
        # Step 2: Calculate similarity
        self.calculate_similarity()
        
        # Step 3: Cluster reviews
        self.cluster_labels = self.cluster_reviews()
        
        # Step 4: Analyze clusters
        cluster_analysis = self.analyze_clusters(reviews_df)
        
        # Step 5: Find representative reviews
        representative_reviews = self.find_representative_reviews(
            reviews_df,
            top_n=representative_per_cluster
        )
        
        # Prepare summary
        summary = {
            'n_reviews': len(reviews_df),
            'n_clusters': self.n_clusters,
            'cluster_analysis': cluster_analysis,
            'representative_reviews': representative_reviews,
            'cluster_labels': self.cluster_labels.tolist()
        }
        
        return summary
    
    def save_results(self, summary, output_dir):
        """
        Save summarization results.
        
        Args:
            summary (dict): Summary results
            output_dir (str): Output directory path
        """
        import json
        
        # Save summary as JSON
        summary_path = os.path.join(output_dir, 'review_summary.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"✓ Summary saved to: {summary_path}")
        
        # Save vectorizer and similarity matrix
        vectorizer_path = os.path.join(output_dir, 'tfidf_vectorizer.pkl')
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print(f"✓ Vectorizer saved to: {vectorizer_path}")
        
        similarity_path = os.path.join(output_dir, 'similarity_matrix.pkl')
        with open(similarity_path, 'wb') as f:
            pickle.dump(self.similarity_matrix, f)
        print(f"✓ Similarity matrix saved to: {similarity_path}")
        
        # Create readable summary CSV
        self._create_summary_csv(summary, output_dir)
    
    def _create_summary_csv(self, summary, output_dir):
        """
        Create a CSV file with representative reviews.
        
        Args:
            summary (dict): Summary results
            output_dir (str): Output directory
        """
        rows = []
        
        for cluster_id, reviews in summary['representative_reviews'].items():
            cluster_info = summary['cluster_analysis'][cluster_id]
            cluster_size = cluster_info['size']
            cluster_themes = ', '.join([t[0] for t in cluster_info['themes'][:5]])
            
            for rank, review in enumerate(reviews, 1):
                rows.append({
                    'cluster_id': cluster_id,
                    'cluster_size': cluster_size,
                    'cluster_themes': cluster_themes,
                    'rank_in_cluster': rank,
                    'review_index': review['index'],
                    'rating': review['rating'],
                    'similarity_to_center': review['similarity_to_center'],
                    'comment': review['comment'],
                    'cleaned_text': review['cleaned_text']
                })
        
        df = pd.DataFrame(rows)
        csv_path = os.path.join(output_dir, 'representative_reviews.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"✓ Representative reviews CSV saved to: {csv_path}")


def main():
    """
    Main execution function.
    """
    import sys
    
    # Default paths
    input_file = os.path.join('data', 'reviews_cleaned.csv')
    output_dir = 'phase3'
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"❌ Error: Input file not found: {input_file}")
        sys.exit(1)
    
    # Load reviews
    print(f"Loading reviews from: {input_file}")
    df = pd.read_csv(input_file)
    print(f"✓ Loaded {len(df)} reviews")
    
    # Load sentiment analysis results if available
    sentiment_file = os.path.join('phase2', 'sentiment_analysis.csv')
    if os.path.exists(sentiment_file):
        df_sentiment = pd.read_csv(sentiment_file)
        if 'sentiment' in df_sentiment.columns:
            df['sentiment'] = df_sentiment['sentiment']
            print("✓ Loaded sentiment information")
    
    # Initialize summarizer
    summarizer = ReviewSummarizer(n_clusters=5)
    
    # Perform summarization
    summary = summarizer.summarize_reviews(df, representative_per_cluster=3)
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    summarizer.save_results(summary, output_dir)
    
    # Print summary
    print("\n" + "="*70)
    print("  SUMMARIZATION COMPLETE")
    print("="*70)
    print(f"\nTotal reviews analyzed: {summary['n_reviews']}")
    print(f"Number of clusters: {summary['n_clusters']}")
    print(f"Representative reviews per cluster: 3")
    print(f"Total representative reviews: {len(summary['representative_reviews']) * 3}")
    
    print("\n" + "="*70)
    print("  REPRESENTATIVE REVIEWS BY CLUSTER")
    print("="*70)
    
    for cluster_id in sorted(summary['representative_reviews'].keys()):
        cluster_info = summary['cluster_analysis'][cluster_id]
        reviews = summary['representative_reviews'][cluster_id]
        
        print(f"\n{'─'*70}")
        print(f"Cluster {cluster_id}: {cluster_info['size']} reviews ({cluster_info['percentage']:.1f}%)")
        print(f"Average Rating: {cluster_info['avg_rating']:.2f}/5")
        print(f"Key Themes: {', '.join([t[0] for t in cluster_info['themes'][:5]])}")
        print(f"{'─'*70}")
        
        for i, review in enumerate(reviews, 1):
            print(f"\n  Representative Review #{i}:")
            print(f"  Rating: {review['rating']}/5")
            print(f"  Similarity to cluster: {review['similarity_to_center']:.4f}")
            comment = review['comment'][:150] + '...' if len(review['comment']) > 150 else review['comment']
            print(f"  Comment: {comment}")
    
    print("\n" + "="*70)
    print("✅ Review summarization completed successfully!")
    print("="*70)


if __name__ == "__main__":
    main()
