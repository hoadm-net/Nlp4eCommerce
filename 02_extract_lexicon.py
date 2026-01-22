"""
Trích xuất từ điển cảm xúc thành 2 file text:
- negative_words.txt: Từ tiêu cực (score < 0)
- positive_words.txt: Từ tích cực (score > 0)
"""

import json

# Đọc model từ file
model_file = 'models/02_sentiment_lexicon_model.json'
with open(model_file, 'r', encoding='utf-8') as f:
    model = json.load(f)

lexicon = model['lexicon']

# Phân loại từ
negative_words = []
positive_words = []

for word, score in lexicon.items():
    if score < 0:
        negative_words.append((word, score))
    elif score > 0:
        positive_words.append((word, score))

# Sắp xếp theo score (từ cực đoan nhất đến gần 0 nhất)
negative_words.sort(key=lambda x: x[1])  # Từ nhỏ nhất (-1.0) đến gần 0
positive_words.sort(key=lambda x: x[1], reverse=True)  # Từ lớn nhất (1.0) đến gần 0

print("=" * 60)
print("TRÍCH XUẤT TỪ ĐIỂN CẢM XÚC")
print("=" * 60)

# Lưu từ tiêu cực
negative_file = 'data/negative_words.txt'
with open(negative_file, 'w', encoding='utf-8') as f:
    f.write("# TỪ ĐIỂN CẢM XÚC TIÊU CỰC\n")
    f.write("# Định dạng: từ | score\n")
    f.write(f"# Tổng số từ: {len(negative_words)}\n")
    f.write("# Score < 0: càng âm càng tiêu cực\n")
    f.write("#" + "=" * 58 + "\n\n")
    
    for word, score in negative_words:
        f.write(f"{word} | {score:.3f}\n")

print(f"\n✓ Đã lưu {len(negative_words)} từ tiêu cực vào: {negative_file}")

# Lưu từ tích cực
positive_file = 'data/positive_words.txt'
with open(positive_file, 'w', encoding='utf-8') as f:
    f.write("# TỪ ĐIỂN CẢM XÚC TÍCH CỰC\n")
    f.write("# Định dạng: từ | score\n")
    f.write(f"# Tổng số từ: {len(positive_words)}\n")
    f.write("# Score > 0: càng dương càng tích cực\n")
    f.write("#" + "=" * 58 + "\n\n")
    
    for word, score in positive_words:
        f.write(f"{word} | {score:.3f}\n")

print(f"✓ Đã lưu {len(positive_words)} từ tích cực vào: {positive_file}")

# Hiển thị thống kê
print("\n" + "=" * 60)
print("THỐNG KÊ TỪ ĐIỂN")
print("=" * 60)
print(f"Tổng số từ: {len(lexicon)}")
print(f"Từ tiêu cực (score < 0): {len(negative_words)}")
print(f"Từ tích cực (score > 0): {len(positive_words)}")
print(f"Từ trung tính (score = 0): {len(lexicon) - len(negative_words) - len(positive_words)}")

# Hiển thị mẫu
print("\n📉 Top 5 từ tiêu cực:")
for word, score in negative_words[:5]:
    print(f"   {word:20s} | {score:.3f}")

print("\n📈 Top 5 từ tích cực:")
for word, score in positive_words[:5]:
    print(f"   {word:20s} | {score:.3f}")
