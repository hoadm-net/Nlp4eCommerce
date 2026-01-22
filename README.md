# NLP Teaching Repository - Vietnamese

Bộ tài liệu và code mẫu giảng dạy xử lý ngôn ngữ tự nhiên (NLP) tiếng Việt cho sinh viên khối ngành kinh tế.

## 📚 Tổng quan

Repository này bao gồm **3 bài toán NLP cơ bản**:

1. **Text Classification** (Phân loại văn bản)
2. **Sentiment Analysis** (Phân tích cảm xúc)  
3. **Text Summarization** (Tóm tắt văn bản)

Mỗi bài toán có script code mẫu, dữ liệu, và tài liệu hướng dẫn chi tiết.

## 🎯 Cấu trúc Project

```
crawler/
├── 01_classify_by_frequency.py    # Bài 01: Text Classification
├── 01_README.md                    # Hướng dẫn bài 01
├── 02_classify_sentiment_frequency.py  # Bài 02: Sentiment (Frequency)
├── 02_classify_sentiment_lexicon.py    # Bài 02: Sentiment (Lexicon)
├── 02_extract_lexicon.py           # Bài 02: Trích xuất từ điển
├── 02_README.md                    # Hướng dẫn bài 02
├── 03_summarize_tfidf.py           # Bài 03: Text Summarization
├── 03_visualize_tfidf.py           # Bài 03: Visualization
├── 03_README.md                    # Hướng dẫn bài 03
├── data/                           # Dữ liệu train/test
├── models/                         # Models đã train
└── results/                        # Kết quả và visualization
```

## 📖 Chi tiết các bài toán

### Bài 01: Text Classification (Phân loại văn bản)
**Phương pháp:** Frequency Counting  
**Dữ liệu:** Tin tức Kinh tế vs Thời sự  
**Accuracy:** 80% (16/20)

📄 Xem chi tiết: [01_README.md](01_README.md)

```bash
python 01_classify_by_frequency.py
```

---

### Bài 02: Sentiment Analysis (Phân tích cảm xúc)
**Phương pháp:** 
- Frequency Counting (50% accuracy)
- Sentiment Lexicon (80% accuracy - **+30% improvement**)

**Dữ liệu:** Đánh giá giảng viên (100 train, 30 test)  
**Đặc điểm:** Có nhiễu từ phủ định

📄 Xem chi tiết: [02_README.md](02_README.md)

```bash
# Phương pháp 1: Frequency (baseline)
python 02_classify_sentiment_frequency.py

# Phương pháp 2: Lexicon (cải thiện)
python 02_classify_sentiment_lexicon.py

# Trích xuất từ điển
python 02_extract_lexicon.py
```

---

### Bài 03: Text Summarization (Tóm tắt văn bản)
**Phương pháp:** TF-IDF  
**Input:** Văn bản 16 câu về Tết Nguyên Đán  
**Output:** 5 câu quan trọng nhất (31%)

📄 Xem chi tiết: [03_README.md](03_README.md)

```bash
# Tóm tắt văn bản
python 03_summarize_tfidf.py

# Tạo visualization
python 03_visualize_tfidf.py
```

## 🛠 Cài đặt môi trường

**Yêu cầu:** Python 3.11

1. Tạo môi trường ảo:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

2. Cài đặt thư viện:
```bash
pip install feedparser requests beautifulsoup4 lxml pandas openpyxl underthesea
```

## Sử dụng

Chỉ cần chạy:
```bash
python crawl_thanhnien.py
```

Script sẽ tự động:
1. Crawl dữ liệu từ RSS
2. Decode HTML entities
3. Tách từ tiếng Việt (underthesea)
4. Lọc blacklist keywords
5. Phân tích và chọn mẫu có overlap keywords
6. Trộn dữ liệu ngẫu nhiên
7. Xuất ra 2 file Excel trong folder `data/`

## Kết quả

- `data/train.xlsx`: 50 mẫu training (25 kinh-te + 25 thoi-su)
- `data/test.xlsx`: 20 mẫu testing (10 kinh-te + 10 thoi-su)

Mỗi file có 2 cột: matplotlib seaborn numpy
```

## 📊 Kết quả so sánh

| Bài toán | Phương pháp | Accuracy | Đặc điểm |
|----------|-------------|----------|----------|
| **01. Text Classification** | Frequency Counting | 80% | Phân loại tin tức |
| **02. Sentiment Analysis** | Frequency Counting | 50% | Baseline |
| **02. Sentiment Analysis** | Sentiment Lexicon | 80% | ✅ +30% improvement |
| **03. Text Summarization** | TF-IDF | 31% compression | 5/16 câu |

## 🎓 Mục đích giảng dạy

Repository này được thiết kế cho:
- ✅ Sinh viên khối ngành **kinh tế** học NLP cơ bản
- ✅ Hiểu thuật toán qua **code đơn giản**, dễ đọc
- ✅ Thực hành với **dữ liệu tiếng Việt** thực tế
- ✅ So sánh hiệu quả của **các phương pháp khác nhau**

### Progression học tập:

1. **Bài 01** - Làm quen với frequency counting, word segmentation
2. **Bài 02** - Hiểu hạn chế của frequency, tìm cách cải thiện bằng lexicon
3. **Bài 03** - Áp dụng TF-IDF cho bài toán khác (summarization)

## 📂 Dữ liệu

### Text Classification (Bài 01)
- `data/train.xlsx`: 50 mẫu (25 kinh-tế + 25 thời sự)
- `data/private_test.xlsx`: 20 mẫu test

### Sentiment Analysis (Bài 02)
- `data/sentiment_train.csv`: 100 mẫu (50 negative + 50 positive)
- `data/sentiment_test.csv`: 30 mẫu (có nhiễu từ phủ định)
- `data/negative_words.txt`: 64 từ tiêu cực
- `data/positive_words.txt`: 45 từ tích cực

### Text Summarization (Bài 03)
- Văn bản về Tết Nguyên Đán (hardcoded trong script)

## 🔧 Tiện ích

### Crawl dữ liệu mới (cho Bài 01)
```bash
python crawl_thanhnien.py
```
Crawl tin tức từ RSS Thanh Niên, tự động tách từ và tạo train/test.

### Tạo dữ liệu sentiment (cho Bài 02)
```bash
python create_sentiment_data.py
```
Tạo sentiment train/test với các case có từ phủ định.

## 📝 Lưu ý

- Tất cả script đều có **output chi tiết** để sinh viên hiểu từng bước
- Model và results tự động lưu vào `models/` và `results/`
- Code viết đơn giản, **không dùng framework phức tạp**
- Thích hợp cho **giảng dạy từng bước** trong lớp học

## 📚 Tài liệu tham khảo

- [Underthesea](https://github.com/undertheseanlp/underthesea) - Vietnamese NLP Toolkit
- TF-IDF: Term Frequency - Inverse Document Frequency
- Sentiment Lexicon: Dictionary-based sentiment analysis

---

**Phát triển bởi:** Teaching Team  
**Mục đích:** Giảng dạy NLP cho sinh viên khối ngành kinh tế