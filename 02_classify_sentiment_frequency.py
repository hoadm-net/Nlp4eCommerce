"""
Script phân loại cảm xúc sử dụng phương pháp đếm tần suất
- Đọc sentiment_train.csv và sentiment_test.csv
- Đếm tần suất từ trong mỗi class (0=negative, 1=positive)
- Phân loại bằng cách tính tổng tần suất các từ
- Phân tích ảnh hưởng của từ phủ định
"""

import pandas as pd
from underthesea import word_tokenize
from collections import Counter
import json

# Từ phủ định trong tiếng Việt
NEGATION_WORDS = ['không', 'chẳng', 'chả', 'chưa', 'không_thể', 
                  'nhưng', 'mà', 'dù', 'tuy_nhiên', 'song']

def tokenize_text(text):
    """Tokenize văn bản với underthesea"""
    try:
        tokens = word_tokenize(text, format="text")
        return tokens.lower().split()
    except:
        return text.lower().split()

def has_negation(words):
    """Kiểm tra câu có từ phủ định không"""
    return any(neg in words for neg in NEGATION_WORDS)

def train_frequency_model(train_file):
    """
    Đếm tần suất từ trong mỗi class
    Return: word_freq = {0: Counter(), 1: Counter()}
    """
    print("="*70)
    print("HUẤN LUYỆN MÔ HÌNH TẦN SUẤT")
    print("="*70)
    
    # Đọc dữ liệu train
    df_train = pd.read_csv(train_file)
    print(f"\nĐã đọc {len(df_train)} mẫu train")
    print(f"  - Negative (0): {sum(df_train['label']==0)}")
    print(f"  - Positive (1): {sum(df_train['label']==1)}")
    
    # Đếm từ cho mỗi class
    word_freq = {0: Counter(), 1: Counter()}
    
    for idx, row in df_train.iterrows():
        text = row['text']
        label = row['label']
        
        # Tokenize
        words = tokenize_text(text)
        
        # Đếm tần suất
        for word in words:
            word_freq[label][word] += 1
    
    print(f"\nSố từ unique:")
    print(f"  - Negative: {len(word_freq[0])}")
    print(f"  - Positive: {len(word_freq[1])}")
    
    # Hiển thị top từ mỗi class
    print("\n--- TOP 10 TỪ PHỔ BIẾN NHẤT MỖI CLASS ---")
    print("\nNegative (0):")
    for word, count in word_freq[0].most_common(10):
        print(f"  {word}: {count}")
    
    print("\nPositive (1):")
    for word, count in word_freq[1].most_common(10):
        print(f"  {word}: {count}")
    
    return word_freq

def classify_text(text, word_freq):
    """
    Phân loại văn bản bằng tần suất từ
    Score = Σ(tần suất từ trong class)
    """
    words = tokenize_text(text)
    
    # Tính score cho mỗi class
    scores = {}
    for label in [0, 1]:
        score = sum(word_freq[label].get(word, 0) for word in words)
        scores[label] = score
    
    # Chọn class có score cao hơn
    predicted_label = max(scores, key=scores.get)
    
    return predicted_label, scores, words

def evaluate_model(test_file, word_freq):
    """Đánh giá mô hình trên tập test"""
    print("\n" + "="*70)
    print("ĐÁNH GIÁ MÔ HÌNH")
    print("="*70)
    
    # Đọc dữ liệu test
    df_test = pd.read_csv(test_file)
    print(f"\nĐã đọc {len(df_test)} mẫu test")
    
    # Phân loại từng mẫu
    results = []
    correct = 0
    
    for idx, row in df_test.iterrows():
        text = row['text']
        true_label = row['label']
        
        predicted_label, scores, words = classify_text(text, word_freq)
        
        is_correct = (predicted_label == true_label)
        if is_correct:
            correct += 1
        
        has_neg = has_negation(words)
        
        results.append({
            'index': idx,
            'text': text,
            'true_label': true_label,
            'predicted_label': predicted_label,
            'scores': scores,
            'correct': is_correct,
            'has_negation': has_neg,
            'words': words
        })
    
    accuracy = correct / len(df_test) * 100
    
    print(f"\nKết quả:")
    print(f"  - Độ chính xác: {accuracy:.1f}% ({correct}/{len(df_test)})")
    print(f"  - Số câu dự đoán đúng: {correct}")
    print(f"  - Số câu dự đoán sai: {len(df_test) - correct}")
    
    return results, accuracy

def analyze_negation_impact(results):
    """Phân tích ảnh hưởng của từ phủ định"""
    print("\n" + "="*70)
    print("PHÂN TÍCH ẢNH HƯỞNG CỦA TỪ PHỦ ĐỊNH")
    print("="*70)
    
    # Phân loại theo có/không có từ phủ định
    with_neg = [r for r in results if r['has_negation']]
    without_neg = [r for r in results if not r['has_negation']]
    
    print(f"\nCâu có từ phủ định: {len(with_neg)}")
    print(f"Câu không có từ phủ định: {len(without_neg)}")
    
    # Độ chính xác theo nhóm
    if with_neg:
        acc_with_neg = sum(1 for r in with_neg if r['correct']) / len(with_neg) * 100
        print(f"\nĐộ chính xác câu CÓ từ phủ định: {acc_with_neg:.1f}%")
    
    if without_neg:
        acc_without_neg = sum(1 for r in without_neg if r['correct']) / len(without_neg) * 100
        print(f"Độ chính xác câu KHÔNG CÓ từ phủ định: {acc_without_neg:.1f}%")
    
    # Phân tích các trường hợp sai có từ phủ định
    wrong_with_neg = [r for r in with_neg if not r['correct']]
    
    if wrong_with_neg:
        print(f"\n--- {len(wrong_with_neg)} TRƯỜNG HỢP SAI CÓ TỪ PHỦ ĐỊNH ---")
        
        for i, r in enumerate(wrong_with_neg, 1):
            true_label_text = "positive" if r['true_label'] == 1 else "negative"
            pred_label_text = "positive" if r['predicted_label'] == 1 else "negative"
            
            # Tìm từ phủ định trong câu
            neg_words = [w for w in r['words'] if w in NEGATION_WORDS]
            
            print(f"\n{i}. Câu {r['index']+1}:")
            print(f"   Text: {r['text'][:100]}{'...' if len(r['text']) > 100 else ''}")
            print(f"   Nhãn thật: {true_label_text} | Dự đoán: {pred_label_text}")
            print(f"   Từ phủ định: {', '.join(neg_words)}")
            print(f"   Scores: negative={r['scores'][0]}, positive={r['scores'][1]}")

def analyze_difficult_cases(results):
    """Phân tích các trường hợp khó (confusing cases)"""
    print("\n" + "="*70)
    print("PHÂN TÍCH CÁC TRƯỜNG HỢP KHÓ")
    print("="*70)
    
    # Lấy các trường hợp sai
    wrong_cases = [r for r in results if not r['correct']]
    
    if not wrong_cases:
        print("\nKhông có trường hợp nào bị sai!")
        return
    
    print(f"\nTổng số câu sai: {len(wrong_cases)}")
    
    for i, r in enumerate(wrong_cases, 1):
        true_label_text = "positive" if r['true_label'] == 1 else "negative"
        pred_label_text = "positive" if r['predicted_label'] == 1 else "negative"
        
        print(f"\n{i}. Câu {r['index']+1}:")
        print(f"   Text: {r['text']}")
        print(f"   Nhãn thật: {true_label_text} | Dự đoán: {pred_label_text}")
        print(f"   Có từ phủ định: {'Có' if r['has_negation'] else 'Không'}")
        print(f"   Scores: negative={r['scores'][0]}, positive={r['scores'][1]}")
        
        # Tìm từ tích cực/tiêu cực trong câu để giải thích
        print(f"   Số từ: {len(r['words'])}")

def save_results(results, word_freq, accuracy, output_file):
    """Lưu kết quả ra file JSON"""
    output = {
        'accuracy': accuracy,
        'total_test': len(results),
        'correct': sum(1 for r in results if r['correct']),
        'wrong': sum(1 for r in results if not r['correct']),
        'model': {
            'negative_vocab_size': len(word_freq[0]),
            'positive_vocab_size': len(word_freq[1])
        },
        'results': []
    }
    
    for r in results:
        output['results'].append({
            'index': r['index'],
            'text': r['text'],
            'true_label': int(r['true_label']),
            'predicted_label': int(r['predicted_label']),
            'correct': r['correct'],
            'has_negation': r['has_negation'],
            'scores': {k: int(v) for k, v in r['scores'].items()}
        })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ Đã lưu kết quả tại: {output_file}")

def main():
    # File paths
    train_file = 'data/sentiment_train.csv'
    test_file = 'data/sentiment_test.csv'
    model_file = 'models/02_sentiment_frequency_model.json'
    result_file = 'results/02_sentiment_frequency_results.json'
    
    # Tạo thư mục nếu chưa có
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # 1. Huấn luyện mô hình
    word_freq = train_frequency_model(train_file)
    
    # 2. Đánh giá mô hình
    results, accuracy = evaluate_model(test_file, word_freq)
    
    # 3. Phân tích ảnh hưởng của từ phủ định
    analyze_negation_impact(results)
    
    # 4. Phân tích các trường hợp khó
    analyze_difficult_cases(results)
    
    # 5. Lưu kết quả
    save_results(results, word_freq, accuracy, result_file)
    
    # Lưu model
    model_data = {
        'negative': dict(word_freq[0]),
        'positive': dict(word_freq[1])
    }
    with open(model_file, 'w', encoding='utf-8') as f:
        json.dump(model_data, f, ensure_ascii=False, indent=2)
    print(f"✓ Đã lưu mô hình tại: {model_file}")

if __name__ == '__main__':
    main()
