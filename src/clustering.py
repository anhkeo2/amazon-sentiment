import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def perform_clustering(df, n_clusters=5):
    """
    Phân cụm văn bản bằng TF-IDF và K-Means.
    """
    # 1. Vector hóa văn bản bằng TF-IDF
    tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['cleaned_review'])
    
    # 2. Chạy thuật toán K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(tfidf_matrix)
    
    # 3. Tính toán Silhouette Score (Đánh giá độ tốt của phân cụm)
    score = silhouette_score(tfidf_matrix, df['cluster'])
    print(f"--- Silhouette Score cho {n_clusters} cụm: {score:.4f} ---")
    
    # 4. Tìm các từ khóa đại diện cho mỗi cụm (Top terms)
    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
    terms = tfidf.get_feature_names_out()
    
    cluster_keywords = {}
    for i in range(n_clusters):
        top_terms = [terms[ind] for ind in order_centroids[i, :10]]
        cluster_keywords[i] = top_terms
        
    return df, cluster_keywords, score