import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def get_top_rules(df, sentiment_label, min_support=0.01, min_threshold=0.5):
    """
    Tách dữ liệu theo sentiment và tìm luật kết hợp trên tập từ khóa.
    """
    # 1. Lọc theo sentiment (0: tiêu cực, 1: tích cực)
    subset = df[df['sentiment'] == sentiment_label]['cleaned_review']
    
    # 2. Chuyển đổi văn bản thành dạng ma trận One-hot (Dạng giỏ hàng)
    # Chúng ta chỉ lấy các từ xuất hiện phổ biến để tránh làm bùng nổ bộ nhớ
    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer = CountVectorizer(max_features=100, stop_words='english', binary=True)
    X = vectorizer.fit_transform(subset)
    
    # Tạo DataFrame từ ma trận thưa
    df_words = pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())
    
    # 3. Chạy thuật toán Apriori
    frequent_itemsets = apriori(df_words, min_support=min_support, use_colnames=True)
    
    if frequent_itemsets.empty:
        return pd.DataFrame()

    # 4. Tạo luật kết hợp
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_threshold)
    
    # Sắp xếp theo độ tin cậy (confidence)
    return rules.sort_values('confidence', ascending=False)