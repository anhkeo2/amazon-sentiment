import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    return text.strip()

def load_and_preprocess(input_path, output_path, sample_size=50000):
    print(f"--- Đang đọc dữ liệu từ: {input_path} ---")
    
    # Đọc CSV không có header, đặt tên cột thủ công
    # Cột 0 là label (1: Negative, 2: Positive), Cột 2 là nội dung review
    df = pd.read_csv(input_path, header=None, names=['label', 'title', 'reviewText'])
    
    # Lấy mẫu để chạy cho nhanh (Optional)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    
    print("--- Đang làm sạch văn bản... ---")
    df['cleaned_review'] = df['reviewText'].apply(clean_text)
    
    # Chuyển label: Trong dataset này 1 -> 0 (Neg), 2 -> 1 (Pos)
    df['sentiment'] = df['label'].apply(lambda x: 1 if x == 2 else 0)
    
    # Lưu kết quả
    df[['cleaned_review', 'sentiment']].to_parquet(output_path, index=False)
    print(f"--- Đã lưu {len(df)} dòng dữ liệu sạch tại: {output_path} ---")
    return df

if __name__ == "__main__":
    # Test nhanh module
    sample_text = "This product is GREAT! I bought it for 20$."
    print(f"Raw: {sample_text} -> Cleaned: {clean_text(sample_text)}")