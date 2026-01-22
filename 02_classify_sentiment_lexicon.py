"""
Bài 04: Phân loại cảm xúc bằng Từ điển cảm xúc (Sentiment Lexicon)
- Xây dựng từ điển từ tích cực/tiêu cực
- Mỗi từ có điểm sentiment: positive > 0, negative < 0
- So sánh với Frequency Counting
"""

import pandas as pd
import json
from underthesea import word_tokenize
from collections import Counter

def load_sentiment_lexicon(negative_file, positive_file):
    """
    Đọc từ điển cảm xúc từ 2 file text
    - negative_file: Chứa từ tiêu cực (score < 0)
    - positive_file: Chứa từ tích cực (score > 0)
    """
    print("=" * 60)
    print("BƯỚC 1: ĐỌC TỪ ĐIỂN CẢM XÚC")
    print("=" * 60)
    
    lexicon = {}
    
    # Đọc từ tiêu cực
    print(f"\nĐọc từ tiêu cực: {negative_file}")
    with open(negative_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # Bỏ qua comment và dòng trống
            if not line or line.startswith('#'):
                continue
            # Parse: "từ | score"
            parts = line.split('|')
            if len(parts) == 2:
                word = parts[0].strip()
                score = float(parts[1].strip())
                lexicon[word] = score
    
    neg_count = len(lexicon)
    print(f"  → Đã đọc {neg_count} từ tiêu cực")
    
    # Đọc từ tích cực
    print(f"\nĐọc từ tích cực: {positive_file}")
    with open(positive_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('|')
            if len(parts) == 2:
                word = parts[0].strip()
                score = float(parts[1].strip())
                lexicon[word] = score
    
    pos_count = len(lexicon) - neg_count
    print(f"  → Đã đọc {pos_count} từ tích cực")
    
    # Sắp xếp và hiển thị
    sorted_lexicon = sorted(lexicon.items(), key=lambda x: x[1])
    
    print(f"\n✓ Tổng số từ trong từ điển: {len(lexicon)}")
    
    print("\n📉 Top 10 từ TIÊU CỰC nhất:")
    for word, score in sorted_lexicon[:10]:
        print(f"  {word:20s} | Score: {score:6.3f}")
    
    print("\n📈 Top 10 từ TÍCH CỰC nhất:")
    for word, score in sorted_lexicon[-10:]:
        print(f"  {word:20s} | Score: {score:6.3f}")
    
    return lexicon

def classify_with_lexicon(text, lexicon):
    """
    Phân loại văn bản bằng từ điển cảm xúc
    
    Phương pháp:
    1. Tokenize văn bản thành các từ
    2. Với mỗi từ, tra score trong từ điển
    3. Cộng tổng score của tất cả từ
    4. score > 0 → positive, score < 0 → negative
    
    Args:
        text: Văn bản cần phân loại
        lexicon: Từ điển cảm xúc {word: score}
    
    Returns:
        predicted_label, total_score, word_scores
    """
    tokens = word_tokenize(text, format="text").split()
    total_score = 0
    word_scores = []
    
    for word in tokens:
        if word in lexicon:
            score = lexicon[word]
            total_score += score
            word_scores.append({
                'word': word,
                'score': score
            })
    
    # Dự đoán: score > 0 → positive, score < 0 → negative
    predicted = 1 if total_score > 0 else 0
    
    return predicted, total_score, word_scores

def evaluate_lexicon(test_file, lexicon):
    """
    Đánh giá hiệu quả của từ điển cảm xúc trên tập test
    """
    print("\n" + "=" * 60)
    print("BƯỚC 2: ĐÁNH GIÁ TRÊN TẬP TEST")
    print("=" * 60)
    
    df = pd.read_csv(test_file)
    df = df[df['label'].isin([0, 1])]
    
    correct = 0
    predictions = []
    
    for idx, row in df.iterrows():
        pred, score, word_scores = classify_with_lexicon(row['text'], lexicon)
        is_correct = (pred == row['label'])
        
        if is_correct:
            correct += 1
        
        predictions.append({
            'text': row['text'],
            'true_label': row['label'],
            'predicted_label': pred,
            'score': score,
            'correct': is_correct,
            'word_scores': word_scores
        })
    
    accuracy = correct / len(df) * 100
    
    print(f"\nTổng số mẫu test: {len(df)}")
    print(f"Số mẫu đúng: {correct}/{len(df)}")
    print(f"Độ chính xác: {accuracy:.1f}%")
    
    return predictions, accuracy

def analyze_wrong_cases(predictions):
    """
    Phân tích các trường hợp dự đoán SAI
    """
    print("\n" + "=" * 60)
    print("BƯỚC 3: PHÂN TÍCH CÁC TRƯỜNG HỢP DỰ ĐOÁN SAI")
    print("=" * 60)
    
    wrong_cases = [p for p in predictions if not p['correct']]
    
    print(f"\nSố case dự đoán sai: {len(wrong_cases)}/{len(predictions)}")
    
    if len(wrong_cases) > 0:
        print(f"\nHiển thị 5 case sai đầu tiên:")
        
        for i, case in enumerate(wrong_cases[:5], 1):
            print(f"\n{'─' * 60}")
            print(f"Case {i}:")
            print(f"Text: {case['text'][:100]}...")
            print(f"\nTrue label: {'Positive' if case['true_label'] == 1 else 'Negative'}")
            print(f"Predicted:  {'Positive' if case['predicted_label'] == 1 else 'Negative'}")
            print(f"Total score: {case['score']:.3f}")
            
            # Hiển thị các từ có score
            if case['word_scores']:
                print(f"\nCác từ đóng góp score:")
                # Sắp xếp theo score tuyệt đối
                sorted_words = sorted(case['word_scores'], 
                                     key=lambda x: abs(x['score']), 
                                     reverse=True)[:5]
                for w in sorted_words:
                    sentiment = "positive" if w['score'] > 0 else "negative"
                    print(f"   {w['word']:20s} → {w['score']:6.3f} ({sentiment})")
    
    return wrong_cases

def main():
    negative_file = 'data/negative_words.txt'
    positive_file = 'data/positive_words.txt'
    test_file = 'data/sentiment_test.csv'
    
    # Bước 1: Đọc từ điển cảm xúc
    lexicon = load_sentiment_lexicon(negative_file, positive_file)
    
    # Bước 2: Đánh giá trên tập test
    predictions, accuracy = evaluate_lexicon(test_file, lexicon)
    
    # Bước 3: Phân tích các case sai
    wrong_cases = analyze_wrong_cases(predictions)
    
    # So sánh với Frequency Counting (baseline)
    print("\n" + "=" * 60)
    print("SO SÁNH VỚI FREQUENCY COUNTING (BÀI 03)")
    print("=" * 60)
    print(f"Frequency Counting: 50.0%")
    print(f"Sentiment Lexicon:  {accuracy:.1f}%")
    print(f"\n✓ Cải thiện: +{accuracy - 50.0:.1f}%")
    
    # Lưu model
    print("\n" + "=" * 60)
    print("LƯU MODEL VÀ KẾT QUẢ")
    print("=" * 60)
    
    model = {
        'lexicon': lexicon,
        'accuracy': accuracy,
        'num_words': len(lexicon)
    }
    
    model_file = 'models/02_sentiment_lexicon_model.json'
    with open(model_file, 'w', encoding='utf-8') as f:
        json.dump(model, f, ensure_ascii=False, indent=2)
    print(f"✓ Model đã lưu: {model_file}")
    
    # Lưu kết quả
    results_file = 'results/02_sentiment_lexicon_results.json'
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    print(f"✓ Kết quả đã lưu: {results_file}")

if __name__ == "__main__":
    main()
