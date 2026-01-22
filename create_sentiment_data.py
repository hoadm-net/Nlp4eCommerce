"""
Script tạo dữ liệu train/test cho bài toán phân tích cảm xúc
- Đọc từ sents.txt và sentiments.txt
- Train: 100 câu rõ ràng (không có từ phủ định phức tạp)
- Test: 30 câu bao gồm 4-5 cases khó bị từ phủ định đảo nghĩa
- Có keyword overlap giữa train và test
"""

import pandas as pd
from underthesea import word_tokenize
import html
import re
import random

# Từ phủ định trong tiếng Việt
NEGATION_WORDS = ['không', 'chẳng', 'chả', 'chưa', 'không_thể']

def clean_text(text):
    """Làm sạch text: decode HTML entities"""
    text = html.unescape(text)
    return text.strip()

def tokenize_text(text):
    """Word tokenization với underthesea"""
    try:
        tokens = word_tokenize(text, format="text")
        return tokens
    except:
        return text

def has_negation(text):
    """Kiểm tra câu có từ phủ định không"""
    tokens = text.lower().split()
    for neg in NEGATION_WORDS:
        if neg in tokens:
            return True
    return False

def is_confusing_negation(text, label):
    """
    Kiểm tra xem câu có phải là case khó (từ phủ định đảo nghĩa) không
    Ví dụ:
    - "không tốt" (label=0) - phủ định từ tích cực => tiêu cực
    - "không tệ" (label=2) - phủ định từ tiêu cực => tích cực
    - "chưa tốt" (label=0) - chưa đạt tích cực => tiêu cực
    """
    text_lower = text.lower()
    
    # Patterns cho negation đảo nghĩa
    positive_words = ['tốt', 'hay', 'đầy_đủ', 'nhiệt_tình', 'dễ_hiểu', 'chi_tiết', 'hiệu_quả']
    negative_words = ['tệ', 'kém', 'chán', 'khó', 'thiếu']
    
    has_neg = has_negation(text)
    
    if has_neg:
        # Negation + positive word => tiêu cực (confusing)
        for pos_word in positive_words:
            if pos_word in text_lower:
                if label == 0:  # Labeled as negative
                    return True
        
        # Negation + negative word => tích cực (confusing)
        for neg_word in negative_words:
            if neg_word in text_lower:
                if label == 2:  # Labeled as positive
                    return True
    
    return False

def calculate_overlap_score(text_tokens, train_keywords):
    """Tính số keyword trong text trùng với train set"""
    text_words = set(text_tokens.lower().split())
    overlap = len(text_words & train_keywords)
    return overlap

def main():
    print("Đọc dữ liệu từ sents.txt và sentiments.txt...")
    
    # Đọc dữ liệu
    with open('data/sents.txt', 'r', encoding='utf-8') as f:
        sents = f.readlines()
    
    with open('data/sentiments.txt', 'r', encoding='utf-8') as f:
        labels = f.readlines()
    
    # Làm sạch và tokenize
    data = []
    for sent, label in zip(sents, labels):
        sent = clean_text(sent)
        label = int(label.strip())
        
        # Chỉ lấy positive (2) và negative (0), bỏ neutral (1)
        if label in [0, 2]:
            sent_tokenized = tokenize_text(sent)
            data.append({
                'text': sent,
                'text_tokenized': sent_tokenized,
                'label': 1 if label == 2 else 0,  # 0=negative, 1=positive
                'has_negation': has_negation(sent_tokenized)
            })
    
    print(f"Tổng số câu positive/negative: {len(data)}")
    
    # Phân loại data
    positive_data = [d for d in data if d['label'] == 1]
    negative_data = [d for d in data if d['label'] == 0]
    
    print(f"Positive: {len(positive_data)}, Negative: {len(negative_data)}")
    
    # ===== TRAIN SET: Chọn 100 câu rõ ràng (không có hoặc ít từ phủ định) =====
    print("\n=== Tạo TRAIN SET ===")
    
    # Lấy positive không có từ phủ định
    positive_clear = [d for d in positive_data if not d['has_negation']]
    random.shuffle(positive_clear)
    train_positive = positive_clear[:50]
    
    # Lấy negative không có từ phủ định phức tạp
    negative_clear = [d for d in negative_data if not d['has_negation']]
    random.shuffle(negative_clear)
    train_negative = negative_clear[:50]
    
    train_data = train_positive + train_negative
    random.shuffle(train_data)
    
    # Tạo train keywords set
    train_keywords = set()
    for d in train_data:
        words = d['text_tokenized'].lower().split()
        train_keywords.update(words)
    
    print(f"Train: {len(train_data)} câu ({len(train_positive)} positive, {len(train_negative)} negative)")
    print(f"Train keywords: {len(train_keywords)} unique words")
    
    # ===== TEST SET: 30 câu bao gồm confusing cases =====
    print("\n=== Tạo TEST SET ===")
    
    # Tìm confusing cases (có từ phủ định đảo nghĩa)
    confusing_cases = []
    for d in data:
        if d in train_data:
            continue
        if is_confusing_negation(d['text_tokenized'], d['label']):
            d['overlap'] = calculate_overlap_score(d['text_tokenized'], train_keywords)
            confusing_cases.append(d)
    
    # Sắp xếp theo overlap giảm dần và chọn 5 cases
    confusing_cases.sort(key=lambda x: x['overlap'], reverse=True)
    test_confusing = confusing_cases[:5]
    
    print(f"Confusing cases tìm được: {len(confusing_cases)}")
    print("5 confusing cases được chọn:")
    for i, d in enumerate(test_confusing, 1):
        label_text = "positive" if d['label'] == 1 else "negative"
        print(f"  {i}. [{label_text}] {d['text'][:80]}... (overlap: {d['overlap']})")
    
    # Chọn 25 câu clean còn lại (có overlap với train)
    remaining_data = [d for d in data if d not in train_data and d not in test_confusing]
    
    # Tính overlap cho remaining data
    for d in remaining_data:
        d['overlap'] = calculate_overlap_score(d['text_tokenized'], train_keywords)
    
    # Sắp xếp theo overlap và chọn 25 câu
    remaining_data.sort(key=lambda x: x['overlap'], reverse=True)
    
    # Cân bằng positive/negative trong 25 câu
    remaining_positive = [d for d in remaining_data if d['label'] == 1][:13]
    remaining_negative = [d for d in remaining_data if d['label'] == 0][:12]
    test_clean = remaining_positive + remaining_negative
    
    # Kết hợp test set
    test_data = test_confusing + test_clean
    random.shuffle(test_data)
    
    print(f"Test: {len(test_data)} câu ({len([d for d in test_data if d['label']==1])} positive, {len([d for d in test_data if d['label']==0])} negative)")
    print(f"Average overlap: {sum(d['overlap'] for d in test_data) / len(test_data):.1f} words")
    
    # ===== Lưu ra CSV =====
    print("\n=== Lưu dữ liệu ===")
    
    # Train CSV
    train_df = pd.DataFrame([
        {
            'text': d['text'],
            'label': d['label']
        }
        for d in train_data
    ])
    train_df.to_csv('data/sentiment_train.csv', index=False, encoding='utf-8')
    print(f"Đã lưu data/sentiment_train.csv ({len(train_df)} samples)")
    
    # Test CSV
    test_df = pd.DataFrame([
        {
            'text': d['text'],
            'label': d['label']
        }
        for d in test_data
    ])
    test_df.to_csv('data/sentiment_test.csv', index=False, encoding='utf-8')
    print(f"Đã lưu data/sentiment_test.csv ({len(test_df)} samples)")
    
    # In thống kê
    print("\n=== Thống kê ===")
    print(f"Train - Positive: {sum(train_df['label']==1)}, Negative: {sum(train_df['label']==0)}")
    print(f"Test - Positive: {sum(test_df['label']==1)}, Negative: {sum(test_df['label']==0)}")
    print(f"Test - Confusing cases: {len(test_confusing)}")
    
    print("\n✅ Hoàn thành!")

if __name__ == '__main__':
    random.seed(42)
    main()
