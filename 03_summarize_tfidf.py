"""
Script tom tat van ban su dung TF-IDF
- Tokenize van ban voi underthesea
- Tach moi cau thanh 1 document
- Tinh TF-IDF cho tung tu
- Tong score TF-IDF tren tung cau
- Chon top 5 cau co score cao nhat (giu thu tu ban dau)
- KHONG loai bo stopwords
"""

import math
from collections import Counter
from underthesea import word_tokenize
import re

# Van ban mau ve Tet Nguyen Dan
TEXT = """
Tết Nguyên Đán là dịp lễ quan trọng nhất trong năm đối với người Việt Nam. Đây là thời điểm mọi người tạm gác công việc để trở về sum họp cùng gia đình. Trước Tết, các gia đình thường dọn dẹp nhà cửa và trang trí không gian sống. Việc chuẩn bị Tết giúp mọi người cảm nhận rõ hơn không khí lễ hội truyền thống.

Trong những ngày cận Tết, chợ và siêu thị trở nên đông đúc hơn bình thường. Người dân mua sắm thực phẩm, quà biếu và các vật dụng cần thiết cho ngày Tết. Bánh chưng, bánh tét là những món ăn truyền thống không thể thiếu. Mâm cơm ngày Tết thể hiện sự gắn kết và lòng biết ơn đối với tổ tiên.

Bên cạnh việc ăn uống, Tết còn gắn liền với nhiều phong tục tập quán. Người lớn thường lì xì cho trẻ em như một lời chúc may mắn đầu năm. Nhiều gia đình đi chùa để cầu bình an và sức khỏe. Những lời chúc Tết được trao nhau với mong muốn một năm mới tốt đẹp hơn.

Ngày nay, cách đón Tết của người trẻ có nhiều thay đổi. Một số người chọn đi du lịch thay vì ở nhà suốt kỳ nghỉ. Tuy nhiên, giá trị sum họp gia đình vẫn được nhiều người coi trọng. Dù hình thức có thay đổi, Tết vẫn giữ vai trò quan trọng trong đời sống tinh thần của người Việt.
"""

def tokenize_text(text):
    """
    Tokenize toàn bộ văn bản bằng underthesea
    Giữ nguyên cấu trúc, chỉ word segmentation
    """
    print("Đang tokenize văn bản...")
    tokenized = word_tokenize(text, format="text")
    print(f"Ví dụ: {tokenized[:100]}...")
    return tokenized

def split_sentences(text):
    """Tách văn bản thành các câu"""
    text = re.sub(r'\s+', ' ', text.strip())
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences

def tokenize_sentence(sentence):
    """Tách câu thành danh sách từ (lowercase, KHÔNG loại stopwords)"""
    words = sentence.lower().split()
    return words

def calculate_tf(words):
    """TF (Term Frequency) = số lần xuất hiện / tổng số từ"""
    total = len(words)
    if total == 0:
        return {}
    
    tf_dict = {}
    word_count = Counter(words)
    
    for word, count in word_count.items():
        tf_dict[word] = count / total
    
    return tf_dict

def calculate_idf(documents):
    """IDF (Inverse Document Frequency) = log(tổng số câu / số câu chứa từ)"""
    N = len(documents)
    idf_dict = {}
    
    # Đếm số document chứa mỗi từ
    word_doc_count = {}
    for doc_words in documents:
        unique_words = set(doc_words)
        for word in unique_words:
            word_doc_count[word] = word_doc_count.get(word, 0) + 1
    
    # Tính IDF
    for word, doc_count in word_doc_count.items():
        idf_dict[word] = math.log(N / doc_count)
    
    return idf_dict

def calculate_tfidf(tf_dict, idf_dict):
    """TF-IDF = TF * IDF"""
    tfidf_dict = {}
    for word, tf_value in tf_dict.items():
        idf_value = idf_dict.get(word, 0)
        tfidf_dict[word] = tf_value * idf_value
    
    return tfidf_dict

def calculate_sentence_score(words, tfidf_dict):
    """Tính tổng score TF-IDF của câu"""
    score = sum(tfidf_dict.get(word, 0) for word in words)
    return score

def summarize(text, top_n=5):
    """Tóm tắt văn bản bằng cách chọn top N câu quan trọng nhất"""
    print("="*70)
    print("BÀI TOÁN TÓM TẮT VĂN BẢN SỬ DỤNG TF-IDF")
    print("="*70)
    
    # Bước 0: Tokenize toàn bộ văn bản
    print("\n--- BƯỚC 0: WORD SEGMENTATION (TOKENIZE) ---")
    text_tokenized = tokenize_text(text)
    
    # Bước 1: Tách câu
    sentences = split_sentences(text_tokenized)
    print(f"\nSố câu trong văn bản: {len(sentences)}")
    print(f"Số câu cần chọn: {top_n}")
    
    # Bước 2: Tokenize mỗi câu
    print("\n--- BƯỚC 1: TOKENIZATION CÁC CÂU ---")
    documents = []
    for i, sent in enumerate(sentences, 1):
        words = tokenize_sentence(sent)
        documents.append(words)
        print(f"Câu {i}: {len(words)} từ - {' '.join(words[:8])}{'...' if len(words) > 8 else ''}")
    
    # Bước 3: Tính IDF cho toàn bộ corpus
    print("\n--- BƯỚC 2: TÍNH IDF (Inverse Document Frequency) ---")
    idf_dict = calculate_idf(documents)
    print(f"Số từ unique trong corpus: {len(idf_dict)}")
    
    # Hiển thị top 10 từ có IDF cao nhất
    top_idf = sorted(idf_dict.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\nTop 10 từ quan trọng (IDF cao):")
    for word, idf_value in top_idf:
        print(f"  {word}: {idf_value:.3f}")
    
    # Bước 4: Tính TF-IDF và score cho mỗi câu
    print("\n--- BƯỚC 3: TÍNH TF-IDF VÀ SCORE CHO MỖI CÂU ---")
    sentence_scores = []
    
    for i, (sent, words) in enumerate(zip(sentences, documents)):
        # Tính TF
        tf_dict = calculate_tf(words)
        
        # Tính TF-IDF
        tfidf_dict = calculate_tfidf(tf_dict, idf_dict)
        
        # Tính tổng score
        score = calculate_sentence_score(words, tfidf_dict)
        
        sentence_scores.append({
            'index': i,
            'sentence': sent,
            'words': words,
            'score': score,
            'tfidf': tfidf_dict
        })
        
        print(f"\nCâu {i+1}: {sent[:70]}{'...' if len(sent) > 70 else ''}")
        print(f"  Score: {score:.4f}")
        
        # Hiển thị top 3 từ quan trọng trong câu
        if tfidf_dict:
            top_words = sorted(tfidf_dict.items(), key=lambda x: x[1], reverse=True)[:3]
            print(f"  Top 3 từ: {', '.join([f'{w}={v:.3f}' for w, v in top_words])}")
    
    # Bước 5: Sắp xếp theo score và chọn top N
    print("\n--- BƯỚC 4: CHỌN TOP CÂU QUAN TRỌNG ---")
    sorted_sentences = sorted(sentence_scores, key=lambda x: x['score'], reverse=True)
    
    print(f"\nXếp hạng câu theo score:")
    for rank, item in enumerate(sorted_sentences, 1):
        print(f"  #{rank}. Câu {item['index']+1} - Score: {item['score']:.4f}")
    
    # Chọn top N và giữ thứ tự ban đầu
    selected = sorted_sentences[:top_n]
    selected = sorted(selected, key=lambda x: x['index'])
    
    # Bước 6: In kết quả
    print("\n" + "="*70)
    print("KẾT QUẢ TÓM TẮT")
    print("="*70)
    print(f"\nĐã chọn {len(selected)}/{len(sentences)} câu quan trọng nhất:\n")
    
    summary = []
    for item in selected:
        summary.append(item['sentence'])
        print(f"Câu {item['index']+1} (Score: {item['score']:.4f}):")
        print(f"  {item['sentence']}\n")
    
    print("="*70)
    print("TÓM TẮT HOÀN CHỈNH")
    print("="*70)
    for i, sent in enumerate(summary, 1):
        print(f"{i}. {sent}")
    
    return summary

def main():
    summary = summarize(TEXT, top_n=5)
    
    print("\n\n" + "="*70)
    print("THUẬT TOÁN TF-IDF")
    print("="*70)
    print("""
1. TF (Term Frequency):
   TF = số lần xuất hiện của từ / tổng số từ trong câu

2. IDF (Inverse Document Frequency):
   IDF = log(tổng số câu / số câu chứa từ)

3. TF-IDF = TF * IDF

4. Score câu = Tổng(TF-IDF của mỗi từ trong câu)
""")

if __name__ == '__main__':
    main()
