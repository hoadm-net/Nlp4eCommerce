# Bài 02: Phân Loại Cảm Xúc (Sentiment Analysis)

Phân loại đánh giá giảng viên bằng 2 phương pháp:
1. **Frequency Counting** - Đếm tần suất từ (baseline)
2. **Sentiment Lexicon** - Từ điển cảm xúc (cải thiện +30%)

## Mô tả bài toán

Phân loại đánh giá giảng viên thành 2 loại:
- **0 = Negative** (tiêu cực)
- **1 = Positive** (tích cực)

**Đặc điểm:** Có nhiễu từ các **từ phủ định** đảo nghĩa câu.

## Dữ liệu

### Train set (100 mẫu)
- 50 negative (rõ ràng, không phủ định phức tạp)
- 50 positive (rõ ràng, không phủ định phức tạp)

### Test set (30 mẫu)
- 17 negative, 13 positive
- **22/30 câu có từ phủ định** (73%)
- Bao gồm các confusing cases:
  - "dù cô rất nhiệt tình... **nhưng** cô nên..." (negative)
  - "nội dung học chất lượng **nhưng** khá đơn giản" (negative)
  - "**không** còn như thời cấp 3" (negative)

## Thuật toán Frequency Counting

### Bước 1: Huấn luyện
Đếm tần suất từ trong mỗi class:
```python
word_freq = {
    0: Counter({'sinh_viên': 8, 'cần': 7, 'hơn': 9, ...}),  # Negative
    1: Counter({'nhiệt_tình': 13, 'dễ': 12, 'hiểu': 10, ...})  # Positive
}
```

### Bước 2: Phân loại
Với văn bản mới:
```python
score_negative = Σ(word_freq[0][word] for word in text)
score_positive = Σ(word_freq[1][word] for word in text)

predicted = argmax(score_negative, score_positive)
```

### Ví dụ

**Text:** "thầy nhiệt tình, giảng dễ hiểu"

**Tokenize:** `['thầy', 'nhiệt_tình', ',', 'giảng', 'dễ', 'hiểu']`

**Tính score:**
- Negative: `0 + 0 + 0 + 0 + 0 + 0 = 0`
- Positive: `0 + 13 + 0 + 5 + 12 + 10 = 40`

**Dự đoán:** Positive ✓ (đúng)

## Kết quả

### Độ chính xác tổng thể: 50% (15/30)

- Đúng: 15 câu
- Sai: 15 câu

### Phân tích theo từ phủ định:

| Nhóm | Số câu | Độ chính xác |
|------|--------|--------------|
| **Có từ phủ định** | 22 | **45.5%** |
| **Không có từ phủ định** | 8 | **62.5%** |

→ **Từ phủ định làm giảm độ chính xác 17%**

## Phân tích chi tiết

### Top từ trong mỗi class

**Negative (50 mẫu):**
```
sinh_viên: 8, nên: 11, cần: 7, hơn: 9
```

**Positive (50 mẫu):**
```
nhiệt_tình: 13, dễ: 12, hiểu: 10, giảng_viên: 14
```

### 12 trường hợp SAI có từ phủ định

#### Case 1: "nhưng" đảo nghĩa
**Text:** "môn học là kiểm chứng phần mềm, **nhưng** tất cả nội dung giảng dạy chỉ là lý thuyết suông"

- **Thực tế:** Negative
- **Dự đoán:** Positive (vì có nhiều từ như "môn học", "phần mềm", "giảng dạy")
- **Lỗi:** Không nhận diện được "nhưng" đảo nghĩa từ tích cực thành tiêu cực

#### Case 2: "dù...nhưng" đảo nghĩa
**Text:** "**dù** cô rất nhiệt tình... **nhưng** cô nên phân bố thời gian"

- **Thực tế:** Negative
- **Dự đoán:** Positive (vì có "nhiệt tình")
- **Lỗi:** Không xử lý được cấu trúc "dù...nhưng"

#### Case 3: "không" phủ định trực tiếp
**Text:** "thầy sử dụng giờ trên lớp **không** hiệu quả"

- **Thực tế:** Negative
- **Dự đoán:** Positive (vì có "hiệu quả")
- **Lỗi:** Không nhận diện "không hiệu quả" = tiêu cực

#### Case 4: "chưa" phủ định gián tiếp
**Text:** "giảng viên **chưa** nắm rõ chương trình"

- **Thực tế:** Negative
- **Dự đoán:** Positive (vì có "chương trình", "giảng viên")
- **Lỗi:** "chưa" làm đảo nghĩa nhưng không được xử lý

### Phân bố từ phủ định trong 12 case sai:

- `nhưng`: 11 lần
- `không`: 10 lần
- `mà`: 5 lần
- `dù`: 3 lần
- `chưa`: 2 lần

## Kết luận

### ❌ Phương pháp Frequency Counting KHÔNG hiệu quả với từ phủ định

**Lý do:**
1. **Không hiểu ngữ cảnh:** "nhiệt tình" được đếm là positive dù đứng sau "dù"
2. **Không xử lý cấu trúc:** "dù...nhưng", "tuy...nhưng" đảo nghĩa hoàn toàn
3. **Không phân biệt:** "hiệu quả" vs "không hiệu quả"
4. **Chỉ đếm từ riêng lẻ:** Bỏ qua quan hệ giữa các từ

### ✓ Khi nào Frequency Counting hiệu quả?

- Văn bản **không có từ phủ định phức tạp**
- Từ tích cực/tiêu cực **rõ ràng, phân biệt**
- Dataset nhỏ, không có training data phức tạp
- Baseline nhanh để so sánh

### 🔄 Giải pháp

Cần phương pháp phức tạp hơn:

1. **N-gram features:** "không hiệu quả" thành 1 feature
2. **Negation handling:** Đảo dấu từ sau từ phủ định
3. **Naive Bayes:** Học xác suất có điều kiện
4. **Neural Networks (LSTM, Transformer):** Hiểu ngữ cảnh tốt hơn

## Files

### Phương pháp 1: Frequency Counting
- **02_classify_sentiment_frequency.py**: Script phân loại bằng tần suất
- **models/02_sentiment_frequency_model.json**: Model đã train
- **results/02_sentiment_frequency_results.json**: Kết quả chi tiết

### Phương pháp 2: Sentiment Lexicon
- **02_classify_sentiment_lexicon.py**: Script phân loại bằng từ điển
- **02_extract_lexicon.py**: Trích xuất từ điển từ model
- **data/negative_words.txt**: 64 từ tiêu cực
- **data/positive_words.txt**: 45 từ tích cực
- **models/02_sentiment_lexicon_model.json**: Model từ điển
- **results/02_sentiment_lexicon_results.json**: Kết quả

### Dữ liệu
- **data/sentiment_train.csv**: 100 mẫu train (50 negative, 50 positive)
- **data/sentiment_test.csv**: 30 mẫu test (22/30 có từ phủ định)

## Chạy code

```bash
# Phương pháp 1: Frequency Counting (50% accuracy)
python 02_classify_sentiment_frequency.py

# Phương pháp 2: Sentiment Lexicon (80% accuracy)
python 02_classify_sentiment_lexicon.py

# Trích xuất từ điển
python 02_extract_lexicon.py
```

## So sánh 2 phương pháp

| Phương pháp | Độ chính xác | Ưu điểm | Nhược điểm |
|------------|-------------|---------|------------|
| **Frequency Counting** | 50% | Đơn giản | Không xử lý phủ định |
| **Sentiment Lexicon** | 80% | Chuẩn hóa score | Vẫn chưa xử lý ngữ cảnh |

**Cải thiện: +30%** khi dùng từ điển thay vì đếm tần suất thuần túy

Output sẽ hiển thị:
- Quá trình huấn luyện
- Đánh giá độ chính xác
- Phân tích ảnh hưởng từ phủ định
- 12 case sai có từ phủ định
- Tất cả 15 case sai

## Bài học

Trong xử lý ngôn ngữ tự nhiên tiếng Việt:
- **Từ phủ định rất phổ biến** và quan trọng
- **Không thể bỏ qua ngữ cảnh** khi phân loại
- **Phương pháp đơn giản** (frequency counting) **không đủ** cho bài toán thực tế
- Cần phương pháp hiểu ngữ nghĩa và quan hệ giữa các từ
