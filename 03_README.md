# Bài 03: Tóm Tắt Văn Bản Sử Dụng TF-IDF

## Mô tả bài toán

Tóm tắt văn bản trích xuất (extractive summarization) bằng cách chọn các câu quan trọng nhất dựa trên điểm số TF-IDF.

**Input:** Văn bản dài (16 câu về Tết Nguyên Đán)  
**Output:** Tóm tắt gồm 5 câu quan trọng nhất (giữ thứ tự ban đầu)

## Thuật toán TF-IDF

### 1. TF (Term Frequency)
```
TF = số lần xuất hiện của từ / tổng số từ trong câu
```
Đo mức độ phổ biến của từ trong câu đó.

### 2. IDF (Inverse Document Frequency)
```
IDF = log(tổng số câu / số câu chứa từ)
```
- Từ xuất hiện ít câu → IDF cao → quan trọng
- Từ xuất hiện nhiều câu → IDF thấp → ít quan trọng (như stopwords)

### 3. TF-IDF
```
TF-IDF = TF × IDF
```
Từ vừa phổ biến trong câu, vừa hiếm trong corpus → score cao.

### 4. Score câu
```
Score câu = Σ(TF-IDF của mỗi từ trong câu)
```
Câu chứa nhiều từ quan trọng → score cao → được chọn vào tóm tắt.

## Các bước thực hiện

1. **Word Segmentation**: Tokenize văn bản với `underthesea`
   - "Tết Nguyên Đán" → "Tết_Nguyên_Đán"
   - "sum họp" → "sum_họp"

2. **Tách câu**: Split văn bản thành 16 câu riêng lẻ

3. **Tính IDF**: Đếm số câu chứa mỗi từ trong toàn bộ văn bản

4. **Tính TF-IDF cho mỗi câu**: 
   - Tính TF của từng từ trong câu
   - Nhân với IDF để có TF-IDF
   - Tính tổng TF-IDF của tất cả từ

5. **Chọn top 5 câu**: Sắp xếp theo score, chọn 5 câu cao nhất

6. **Giữ thứ tự**: Sắp xếp lại 5 câu theo thứ tự xuất hiện ban đầu

## Kết quả

**Văn bản gốc:** 16 câu  
**Tóm tắt:** 5 câu (31% văn bản gốc)

### 5 câu được chọn:

1. **Câu 2** (Score: 2.31): Đây là thời điểm sum họp gia đình
2. **Câu 7** (Score: 2.28): Bánh chưng, bánh tét - món ăn truyền thống
3. **Câu 8** (Score: 2.31): Mâm cơm Tết - gắn kết gia đình
4. **Câu 10** (Score: 2.39): Lì xì cho trẻ em
5. **Câu 14** (Score: 2.51): Người trẻ chọn du lịch

### Top từ quan trọng (IDF cao):

- **việt_nam** (2.773) - chỉ xuất hiện 1 lần
- **tết_nguyên_đán** (2.773) - từ ghép độc đáo
- **lì_xì** (2.773) - phong tục đặc trưng
- **bánh_chưng, bánh_tét** (2.773) - món ăn truyền thống

## Ví dụ chi tiết

**Câu 14:** "Một số người chọn đi du lịch thay vì ở nhà suốt kỳ nghỉ"

**Từ với TF-IDF cao:**
- `một_số`: TF=0.10, IDF=2.77 → TF-IDF=0.277
- `du_lịch`: TF=0.10, IDF=2.77 → TF-IDF=0.277
- `kỳ_nghỉ`: TF=0.10, IDF=2.77 → TF-IDF=0.277

**Score câu:** 2.5087 (cao nhất)

**Giải thích:** Câu này chứa nhiều từ độc đáo (`du_lịch`, `kỳ_nghỉ`) chỉ xuất hiện trong câu này, nên có score cao nhất.

## Trực quan hóa

Script `03_visualize_tfidf.py` tạo 4 biểu đồ:

1. **Bar chart**: Top 15 từ quan trọng (IDF cao)
2. **Bar chart**: Score của 16 câu (highlight 5 câu được chọn màu đỏ)
3. **Heatmap**: Ma trận 16 câu × 12 từ quan trọng (câu được chọn có viền xanh)
4. **Histogram**: Phân bố score (đường trung bình và ngưỡng chọn)

**Output:** `results/03_tfidf_visualization.png`

## Files

- **03_summarize_tfidf.py**: Script chính, in chi tiết từng bước
- **03_visualize_tfidf.py**: Script tạo biểu đồ visualization
- **results/03_tfidf_visualization.png**: Biểu đồ 4 panel

## Chạy code

```bash
# Tóm tắt văn bản (có output chi tiết)
python 03_summarize_tfidf.py

# Tạo visualization
python 03_visualize_tfidf.py
```

## Ưu điểm

- Đơn giản, dễ implement
- Không cần training data
- Hiệu quả cho văn bản ngắn
- Có thể giải thích được (interpretable)

## Nhược điểm

- Không hiểu ngữ nghĩa, ngữ cảnh
- Không xử lý từ đồng nghĩa
- Chỉ dựa vào tần suất xuất hiện
- Không xử lý được quan hệ giữa các câu
- Không xử lý từ phủ định

## Kết luận

TF-IDF là phương pháp baseline tốt cho tóm tắt văn bản:
- Score cao cho từ **vừa phổ biến trong câu, vừa hiếm trong corpus**
- Câu chứa nhiều từ độc đáo → được chọn
- Phù hợp cho văn bản ngắn, các từ quan trọng phân bố đều
