# Phân loại văn bản dựa trên Tần suất Từ

Phương pháp đơn giản nhất để phân loại văn bản: **Đếm tần suất từ xuất hiện**.

## 📖 Ý tưởng

Mỗi lớp văn bản có những **từ đặc trưng** riêng:
- **Kinh tế**: doanh_nghiệp, thuế, đầu_tư, giá, tăng, giảm...
- **Thời sự**: công_an, tỉnh, đảng, bắt, giam, xã_hội...

Khi cần phân loại một văn bản mới:
1. Đếm xem văn bản đó có bao nhiêu từ thuộc mỗi lớp
2. Chọn lớp có nhiều từ khớp nhất

## 🎯 Thuật toán

### Bước 1: Training
```
Với mỗi lớp c:
  Đọc tất cả văn bản trong lớp c
  Đếm tần suất mỗi từ xuất hiện
  Lưu: class_word_count[c][word] = count
```

### Bước 2: Classification
```
Với văn bản mới x:
  Trích xuất keywords từ x
  
  Với mỗi lớp c:
    score[c] = 0
    Với mỗi word trong x:
      Nếu word có trong class_word_count[c]:
        score[c] += class_word_count[c][word]
  
  Trả về: lớp có score cao nhất
```

## 🚀 Sử dụng

### Chạy script:
```bash
python 01_classify_by_frequency.py
```

### Output:
- **Model**: `models/01_frequency_model.json` - Lưu tần suất từ theo lớp
- **Results**: `results/01_frequency_results.json` - Kết quả phân loại chi tiết

## 📊 Kết quả

Trên tập test 20 mẫu:
- **Accuracy: 80%** (16/20 đúng)

### Confusion Matrix:
```
kinh-te:
  → kinh-te: 7/10 (70%)
  → thoi-su: 3/10 (30%)

thoi-su:
  → kinh-te: 1/10 (10%)
  → thoi-su: 9/10 (90%)
```

### Nhận xét:
- ✅ Lớp **thoi-su** phân loại tốt (90%)
- ⚠️ Lớp **kinh-te** còn nhầm lẫn (70%)
- Lý do: Một số từ như "đồng", "hơn", "dự_án" xuất hiện ở cả 2 lớp

## 📝 Ví dụ chi tiết

### Ví dụ 1: Phân loại đúng ✅
```
Văn bản: "MM Mega_Market Việt_Nam tăng 30% hàng hóa Tết Bính_Ngọ, khuyến_mãi dài 40 ngày"
Nhãn đúng: kinh-te

Bước 1: Tách từ
Keywords: [mega_market, việt_nam, tăng, hàng_hóa, tết, bính_ngọ, khuyến_mãi, dài, ngày]

Bước 2: Đếm từ khớp với mỗi lớp
- việt_nam: có trong kinh-te (xuất hiện 7 lần trong train)
- tăng: có trong kinh-te (xuất hiện 5 lần trong train)
- mega_market, hàng_hóa, khuyến_mãi: KHÔNG có trong train (từ mới)

Điểm:
- kinh-te: 7 + 5 = 12 điểm
- thoi-su: 0 điểm

→ Chọn: kinh-te ✅
```

**Giải thích:**
- Dù có nhiều từ mới không xuất hiện trong train, nhưng 2 từ "việt_nam" và "tăng" đủ mạnh để phân loại đúng
- "việt_nam" xuất hiện 7 lần trong train kinh-te → từ quan trọng
- "tăng" (tăng giá, tăng trưởng) là từ đặc trưng của kinh tế

---

### Ví dụ 2: Phân loại sai ❌
```
Văn bản: "Ngân_hàng cho vay hơn 18,4 triệu tỉ đồng"
Nhãn đúng: kinh-te
Dự đoán: thoi-su

Bước 1: Tách từ
Keywords: [ngân_hàng, cho, vay, hơn, triệu, tỉ, đồng]

Bước 2: Đếm từ khớp với mỗi lớp
Trong train set:
- kinh-te: ngân_hàng=0, vay=0, hơn=0, đồng=2
- thoi-su: hơn=6, đồng=5, triệu=2

Từ khớp:
- kinh-te: đồng (2 lần)
- thoi-su: hơn (6 lần) + đồng (5 lần) + triệu (2 lần)

Điểm:
- kinh-te: 2 điểm
- thoi-su: 6 + 5 + 2 = 13 điểm

→ Chọn: thoi-su ❌ (Sai! Đáng lẽ là kinh-te)
```

**Tại sao sai?**
1. **Từ đặc trưng không có trong train**: "ngân_hàng", "vay" không xuất hiện trong 25 mẫu train kinh-te
2. **Từ nhiễu**: "hơn", "đồng", "triệu" xuất hiện nhiều ở thoi-su hơn
   - "hơn 100 người", "hơn 50 tỉ đồng" → Thường dùng trong tin thời sự
   - "đồng" (đồng chí, đồng ý) vs "đồng" (tiền đồng) → Nhập nhằng
3. **Dataset nhỏ**: 25 mẫu train không đủ để cover hết từ vựng kinh tế

**Cách khắc phục:**
- Tăng kích thước tập train
- Thêm trọng số cho từ (TF-IDF)
- Dùng n-grams: "ngân_hàng cho_vay" thay vì từ đơn

---

### Ví dụ 3: Case khó - Phân loại đúng nhờ từ đặc trưng ✅
```
Văn bản: "Phó thủ_tướng chỉ_đạo chuẩn_bị Diễn_đàn Kinh_tế mùa thu 2026"
Nhãn đúng: kinh-te

Bước 1: Tách từ
Keywords: [phó, thủ_tướng, chỉ_đạo, chuẩn_bị, diễn_đàn, kinh_tế, mùa, thu, 2026]

Bước 2: Phân tích
- "thủ_tướng", "chỉ_đạo" → Có vẻ như thoi-su (chính trị)
- NHƯNG: "kinh_tế" → Từ cực kỳ đặc trưng của kinh-te
- "2026", "năm" → Xuất hiện nhiều ở kinh-te (dự báo kinh tế)

Điểm:
- kinh-te: 18 điểm (nhờ "năm", "kinh_tế", ...)
- thoi-su: 5 điểm

→ Chọn: kinh-te ✅
```

**Điểm mạnh:**
- Ngay cả khi có từ "chính trị", từ "kinh_tế" đủ mạnh để quyết định
- Cho thấy từ đặc trưng quan trọng hơn từ ngữ cảnh

## 💡 Ưu điểm

1. **Đơn giản**: Dễ hiểu, dễ implement
2. **Nhanh**: Không cần training phức tạp
3. **Minh bạch**: Có thể giải thích tại sao chọn lớp đó (debug dễ)
4. **Không cần nhiều dữ liệu**: 25 mẫu/lớp đã đủ

## ⚠️ Nhược điểm

1. **Không có trọng số**: Tất cả từ được coi là quan trọng như nhau
   - "doanh_nghiệp" (từ đặc trưng) = "năm" (từ chung chung)
   
2. **Nhạy cảm với từ phổ biến**: Từ xuất hiện ở cả 2 lớp gây nhiễu
   - VD: "đồng", "hơn", "dự_án"

3. **Bỏ qua ngữ cảnh**: Chỉ đếm từ, không quan tâm thứ tự
   - "cho vay lãi suất cao" vs "lãi suất cho vay cao" → Giống nhau

4. **Không học được pattern**: Không tự động tìm ra từ quan trọng

## 🔄 Cải tiến có thể

### 1. Thêm trọng số TF-IDF:
```python
weight(word, class) = TF * IDF
- TF: tần suất tương đối trong lớp
- IDF: độ phân biệt giữa các lớp
```

### 2. Lọc từ chung:
```python
# Bỏ từ xuất hiện đều ở cả 2 lớp
if freq[class1][word] ≈ freq[class2][word]:
    skip(word)
```

### 3. N-grams:
```python
# Thay vì từ đơn, dùng cụm từ
unigram: "cho", "vay"
bigram: "cho_vay", "lãi_suất"
```

## 🎓 Ứng dụng giảng dạy

Phương pháp này rất phù hợp để:
- Giới thiệu khái niệm **phân loại văn bản**
- Hiểu **tầm quan trọng của từ đặc trưng**
- So sánh với phương pháp nâng cao (Naive Bayes, ML)
- Học cách **đánh giá model** (accuracy, confusion matrix)

### Bài tập gợi ý:

1. **Phân tích lỗi**: Tại sao model sai? Từ nào gây nhiễu?
2. **Cải tiến**: Thử thêm trọng số, lọc từ chung
3. **So sánh**: Chạy Naive Bayes, so sánh accuracy
4. **Mở rộng**: Thêm category thứ 3 (VD: thể thao)

## 📁 Cấu trúc file

```
01_classify_by_frequency.py       # Script chính
models/01_frequency_model.json    # Model đã train
results/01_frequency_results.json # Kết quả chi tiết
```

## 🔗 Tham khảo

- [Bag of Words](https://en.wikipedia.org/wiki/Bag-of-words_model)
- [Text Classification](https://en.wikipedia.org/wiki/Document_classification)
- [TF-IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
