#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phân loại văn bản dựa trên ĐẾM TẦN SUẤT TỪ

Phương pháp đơn giản:
1. Đếm số lần mỗi từ xuất hiện trong mỗi lớp
2. Phân loại: Đếm số từ khớp với mỗi lớp
3. Chọn lớp có nhiều từ khớp nhất
"""

import pandas as pd
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set
import json
from pathlib import Path
from underthesea import word_tokenize


class SimpleFrequencyClassifier:
    """Classifier đơn giản chỉ dựa trên đếm tần suất"""
    
    def __init__(self):
        self.class_word_count = {}  # {class: {word: count}}
        self.classes = []
        self.stopwords = self._load_stopwords()
    
    def _load_stopwords(self) -> Set[str]:
        """Load stopwords tiếng Việt"""
        return {
            'và', 'của', 'có', 'các', 'được', 'từ', 'trong', 'cho', 'để',
            'là', 'một', 'này', 'đã', 'với', 'về', 'theo', 'như', 'khi',
            'những', 'người', 'sau', 'đến', 'việc', 'tại', 'trên', 'ra',
            'nên', 'còn', 'bị', 'lại', 'hay', 'thì', 'sẽ', 'không', 'bởi',
            'đang', 'do', 'vào', 'nếu', 'đây', 'nhiều', 'nhất', 'đó',
            'cũng', 'rất', 'đều', 'hoặc', 'nhưng', 'vì', 'nữa',
            'phải', 'ngoài', 'giữa', 'chỉ', 'cả', 'toàn'
        }
    
    def extract_keywords(self, text: str) -> List[str]:
        """Trích xuất keywords từ text"""
        text = text.lower()
        try:
            words = word_tokenize(text, format="text").split()
        except:
            words = text.split()
        
        # Lọc stopwords và từ quá ngắn
        keywords = [
            w for w in words 
            if w not in self.stopwords 
            and len(w) > 2
        ]
        return keywords
    
    def train(self, train_file: str = 'data/train.xlsx'):
        """
        Train classifier từ tập train
        
        Bước 1: Đọc dữ liệu train
        Bước 2: Đếm tần suất từ cho mỗi lớp (ĐƠN GIẢN - không tính trọng số)
        """
        print("\n" + "=" * 60)
        print("BƯỚC 1: ĐỌC DỮ LIỆU TRAIN")
        print("=" * 60)
        
        df = pd.read_excel(train_file)
        print(f"Đã đọc {len(df)} mẫu train")
        print(f"Phân bố: {dict(df['label'].value_counts())}")
        
        self.classes = df['label'].unique().tolist()
        
        print("\n" + "=" * 60)
        print("BƯỚC 2: ĐÊM TẦN SUẤT TỪ THEO LỚP")
        print("=" * 60)
        print("Phương pháp: Đếm đơn giản (không có trọng số)\n")
        
        # Đếm từ theo lớp
        class_word_freq = defaultdict(Counter)
        
        for idx, row in df.iterrows():
            label = row['label']
            title = row['title']
            
            keywords = self.extract_keywords(title)
            class_word_freq[label].update(keywords)
        
        # Lưu kết quả đếm
        self.class_word_count = dict(class_word_freq)
        
        # In thống kê
        for label in self.classes:
            total_words = sum(self.class_word_count[label].values())
            unique_words = len(self.class_word_count[label])
            print(f"{label.upper()}:")
            print(f"  - Tổng số từ: {total_words}")
            print(f"  - Từ unique: {unique_words}")
            print(f"  - Top 15 từ (tần suất cao nhất):")
            for word, count in self.class_word_count[label].most_common(15):
                print(f"      {word:20s} : {count:3d} lần")
            print()
        
        # Lưu model
        self.save_model()
        
        print("✅ Hoàn thành training!")
    
    def classify(self, text: str, verbose: bool = False) -> Tuple[str, Dict[str, int]]:
        """
        Phân loại một văn bản bằng cách đếm số từ khớp
        
        Returns:
            (predicted_class, match_counts_dict)
        """
        keywords = self.extract_keywords(text)
        
        # Đếm số từ khớp với mỗi lớp
        match_counts = {}
        for label in self.classes:
            count = 0
            matched_words = []
            
            for word in keywords:
                if word in self.class_word_count[label]:
                    # Số lần từ này xuất hiện trong train set của lớp
                    freq = self.class_word_count[label][word]
                    count += freq  # Cộng tần suất (từ xuất hiện nhiều = quan trọng hơn)
                    matched_words.append((word, freq))
            
            match_counts[label] = count
            
            if verbose:
                print(f"\n{label}: {count} điểm")
                if matched_words:
                    print("  Matched words:")
                    for word, freq in sorted(matched_words, key=lambda x: x[1], reverse=True)[:5]:
                        print(f"    - {word}: {freq} lần")
        
        # Chọn lớp có số từ khớp nhiều nhất
        predicted = max(match_counts, key=match_counts.get)
        
        return predicted, match_counts
    
    def evaluate(self, test_file: str = 'data/test.xlsx'):
        """Đánh giá trên tập test"""
        print("\n" + "=" * 60)
        print("BƯỚC 3: ĐÁNH GIÁ TRÊN TẬP TEST")
        print("=" * 60)
        
        df = pd.read_excel(test_file)
        print(f"Đã đọc {len(df)} mẫu test")
        
        predictions = []
        true_labels = []
        
        print("\nPhân loại từng mẫu:")
        print("-" * 60)
        
        for idx, row in df.iterrows():
            true_label = row['label']
            title = row['title']
            
            predicted, counts = self.classify(title)
            
            predictions.append(predicted)
            true_labels.append(true_label)
            
            # In kết quả
            correct = "✅" if predicted == true_label else "❌"
            print(f"{idx+1:2d}. {correct} [{true_label}] → [{predicted}] (điểm: {counts[predicted]})")
            print(f"    {title[:70]}...")
            
            # Hiển thị chi tiết nếu sai
            if predicted != true_label:
                print(f"    Điểm: {' | '.join(f'{k}={v}' for k, v in counts.items())}")
        
        # Tính accuracy
        correct = sum(1 for p, t in zip(predictions, true_labels) if p == t)
        accuracy = correct / len(predictions)
        
        print("\n" + "=" * 60)
        print("KẾT QUẢ CUỐI CÙNG")
        print("=" * 60)
        print(f"Accuracy: {accuracy:.2%} ({correct}/{len(predictions)})")
        
        # Confusion matrix
        print("\nConfusion Matrix:")
        for true_label in self.classes:
            print(f"\n{true_label}:")
            for pred_label in self.classes:
                count = sum(1 for t, p in zip(true_labels, predictions) if t == true_label and p == pred_label)
                print(f"  → {pred_label}: {count}")
        
        # Lưu kết quả
        results = {
            'method': 'Simple Frequency Counting',
            'accuracy': accuracy,
            'correct': correct,
            'total': len(predictions),
            'predictions': [
                {
                    'title': df.iloc[i]['title'],
                    'true': true_labels[i],
                    'predicted': predictions[i],
                    'correct': predictions[i] == true_labels[i]
                }
                for i in range(len(predictions))
            ]
        }
        
        output_dir = Path('results')
        output_dir.mkdir(exist_ok=True)
        
        with open('results/01_frequency_results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print("\n✅ Đã lưu kết quả vào: results/01_frequency_results.json")
        
        return accuracy, predictions, true_labels
    
    def save_model(self):
        """Lưu model"""
        output_dir = Path('models')
        output_dir.mkdir(exist_ok=True)
        
        model_data = {
            'method': 'Simple Frequency Counting',
            'classes': self.classes,
            'class_word_count': {
                label: dict(words)
                for label, words in self.class_word_count.items()
            }
        }
        
        with open('models/01_frequency_model.json', 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
        
        print("\n💾 Đã lưu model vào: models/01_frequency_model.json")


def main():
    """Main function"""
    print("\n" + "=" * 60)
    print("PHÂN LOẠI DỰA TRÊN ĐÊM TẦN SUẤT TỪ")
    print("Phương pháp đơn giản: Chỉ đếm, không có trọng số")
    print("=" * 60)
    
    classifier = SimpleFrequencyClassifier()
    
    # Train
    classifier.train()
    
    # Evaluate
    classifier.evaluate()
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)


if __name__ == '__main__':
    main()
