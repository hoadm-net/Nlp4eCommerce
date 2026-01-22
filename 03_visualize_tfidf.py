"""
Script trực quan hóa quá trình TF-IDF trong tóm tắt văn bản
- Tokenize văn bản với underthesea
- Tính TF-IDF cho từng từ
- Tạo các biểu đồ visualization:
  1. Bar chart: Top từ quan trọng (IDF cao)
  2. Bar chart: Score TF-IDF của các câu (highlight 5 câu được chọn)
  3. Heatmap: Ma trận câu × từ quan trọng
"""

import math
from collections import Counter
from underthesea import word_tokenize
import re
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Cấu hình font tiếng Việt cho matplotlib
plt.rcParams['font.family'] = 'DejaVu Sans'

# Văn bản mẫu về Tết Nguyên Đán
TEXT = """
Tết Nguyên Đán là dịp lễ quan trọng nhất trong năm đối với người Việt Nam. Đây là thời điểm mọi người tạm gác công việc để trở về sum họp cùng gia đình. Trước Tết, các gia đình thường dọn dẹp nhà cửa và trang trí không gian sống. Việc chuẩn bị Tết giúp mọi người cảm nhận rõ hơn không khí lễ hội truyền thống.

Trong những ngày cận Tết, chợ và siêu thị trở nên đông đúc hơn bình thường. Người dân mua sắm thực phẩm, quà biếu và các vật dụng cần thiết cho ngày Tết. Bánh chưng, bánh tét là những món ăn truyền thống không thể thiếu. Mâm cơm ngày Tết thể hiện sự gắn kết và lòng biết ơn đối với tổ tiên.

Bên cạnh việc ăn uống, Tết còn gắn liền với nhiều phong tục tập quán. Người lớn thường lì xì cho trẻ em như một lời chúc may mắn đầu năm. Nhiều gia đình đi chùa để cầu bình an và sức khỏe. Những lời chúc Tết được trao nhau với mong muốn một năm mới tốt đẹp hơn.

Ngày nay, cách đón Tết của người trẻ có nhiều thay đổi. Một số người chọn đi du lịch thay vì ở nhà suốt kỳ nghỉ. Tuy nhiên, giá trị sum họp gia đình vẫn được nhiều người coi trọng. Dù hình thức có thay đổi, Tết vẫn giữ vai trò quan trọng trong đời sống tinh thần của người Việt.
"""

def tokenize_text(text):
    """Tokenize toàn bộ văn bản bằng underthesea"""
    tokenized = word_tokenize(text, format="text")
    return tokenized

def split_sentences(text):
    """Tách văn bản thành các câu"""
    text = re.sub(r'\s+', ' ', text.strip())
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences

def tokenize_sentence(sentence):
    """Tách câu thành danh sách từ (lowercase)"""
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
    
    word_doc_count = {}
    for doc_words in documents:
        unique_words = set(doc_words)
        for word in unique_words:
            word_doc_count[word] = word_doc_count.get(word, 0) + 1
    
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

def visualize_tfidf(text, top_n=5):
    """Trực quan hóa quá trình TF-IDF"""
    print("="*70)
    print("TRỰC QUAN HÓA QUÁ TRÌNH TF-IDF")
    print("="*70)
    
    # Tokenize và xử lý văn bản
    print("\nĐang xử lý văn bản...")
    text_tokenized = tokenize_text(text)
    sentences = split_sentences(text_tokenized)
    
    documents = []
    for sent in sentences:
        words = tokenize_sentence(sent)
        documents.append(words)
    
    # Tính IDF
    idf_dict = calculate_idf(documents)
    
    # Tính TF-IDF và score cho mỗi câu
    sentence_scores = []
    all_tfidf_matrices = []
    
    for i, (sent, words) in enumerate(zip(sentences, documents)):
        tf_dict = calculate_tf(words)
        tfidf_dict = calculate_tfidf(tf_dict, idf_dict)
        score = calculate_sentence_score(words, tfidf_dict)
        
        sentence_scores.append({
            'index': i,
            'sentence': sent,
            'score': score,
            'tfidf': tfidf_dict
        })
        all_tfidf_matrices.append(tfidf_dict)
    
    # Chọn top N câu
    sorted_sentences = sorted(sentence_scores, key=lambda x: x['score'], reverse=True)
    selected_indices = set([item['index'] for item in sorted_sentences[:top_n]])
    
    print(f"Số câu: {len(sentences)}")
    print(f"Số câu được chọn: {top_n}")
    print(f"Số từ unique: {len(idf_dict)}")
    
    # Tạo figure với 3 subplots
    fig = plt.figure(figsize=(18, 12))
    
    # =================================================================
    # BIỂU ĐỒ 1: TOP TỪ QUAN TRỌNG (IDF CAO)
    # =================================================================
    ax1 = plt.subplot(2, 2, 1)
    
    # Lấy top 15 từ có IDF cao nhất
    top_words = sorted(idf_dict.items(), key=lambda x: x[1], reverse=True)[:15]
    words_list = [w[0] for w in top_words]
    idf_values = [w[1] for w in top_words]
    
    bars1 = ax1.barh(range(len(words_list)), idf_values, color='steelblue')
    ax1.set_yticks(range(len(words_list)))
    ax1.set_yticklabels(words_list, fontsize=9)
    ax1.set_xlabel('IDF Score', fontsize=11)
    ax1.set_title('Top 15 từ quan trọng (IDF cao)', fontsize=12, fontweight='bold')
    ax1.invert_yaxis()
    ax1.grid(axis='x', alpha=0.3)
    
    # Thêm giá trị lên thanh
    for i, (bar, val) in enumerate(zip(bars1, idf_values)):
        ax1.text(val, i, f' {val:.2f}', va='center', fontsize=8)
    
    # =================================================================
    # BIỂU ĐỒ 2: SCORE CỦA CÁC CÂU (HIGHLIGHT CÂUĐƯỢC CHỌN)
    # =================================================================
    ax2 = plt.subplot(2, 2, 2)
    
    # Tạo danh sách score và màu sắc
    scores = [item['score'] for item in sentence_scores]
    colors = ['#e74c3c' if i in selected_indices else '#95a5a6' 
              for i in range(len(scores))]
    
    bars2 = ax2.bar(range(1, len(scores)+1), scores, color=colors, alpha=0.8)
    ax2.set_xlabel('Số câu', fontsize=11)
    ax2.set_ylabel('TF-IDF Score', fontsize=11)
    ax2.set_title('Score TF-IDF của các câu', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(1, len(scores)+1))
    ax2.grid(axis='y', alpha=0.3)
    
    # Chú thích
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='Câu được chọn'),
        Patch(facecolor='#95a5a6', label='Câu không chọn')
    ]
    ax2.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    # Thêm giá trị lên các câu được chọn
    for i, (bar, score) in enumerate(zip(bars2, scores)):
        if i in selected_indices:
            ax2.text(i+1, score, f'{score:.2f}', 
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # =================================================================
    # BIỂU ĐỒ 3: HEATMAP CÂU × TỪ QUAN TRỌNG
    # =================================================================
    ax3 = plt.subplot(2, 2, 3)
    
    # Lấy top 12 từ quan trọng
    top_words_heatmap = sorted(idf_dict.items(), key=lambda x: x[1], reverse=True)[:12]
    top_words_list = [w[0] for w in top_words_heatmap]
    
    # Tạo ma trận TF-IDF
    matrix = []
    for tfidf_dict in all_tfidf_matrices:
        row = [tfidf_dict.get(word, 0) for word in top_words_list]
        matrix.append(row)
    
    matrix = np.array(matrix)
    
    # Vẽ heatmap
    sns.heatmap(matrix, annot=False, cmap='YlOrRd', cbar_kws={'label': 'TF-IDF'},
                xticklabels=top_words_list, yticklabels=[f'C{i+1}' for i in range(len(sentences))],
                ax=ax3, linewidths=0.5, linecolor='white')
    
    ax3.set_xlabel('Từ quan trọng', fontsize=11)
    ax3.set_ylabel('Câu', fontsize=11)
    ax3.set_title('Heatmap: Câu × Từ quan trọng', fontsize=12, fontweight='bold')
    plt.setp(ax3.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    plt.setp(ax3.get_yticklabels(), fontsize=8)
    
    # Highlight các câu được chọn
    for idx in selected_indices:
        ax3.add_patch(plt.Rectangle((0, idx), len(top_words_list), 1, 
                                    fill=False, edgecolor='blue', lw=2))
    
    # =================================================================
    # BIỂU ĐỒ 4: PHÂN BỐ SCORE
    # =================================================================
    ax4 = plt.subplot(2, 2, 4)
    
    # Histogram của scores
    ax4.hist(scores, bins=10, color='steelblue', alpha=0.7, edgecolor='black')
    ax4.axvline(np.mean(scores), color='red', linestyle='--', linewidth=2, label=f'Trung bình: {np.mean(scores):.2f}')
    ax4.axvline(sorted(scores, reverse=True)[top_n-1], color='green', linestyle='--', linewidth=2, 
                label=f'Ngưỡng chọn: {sorted(scores, reverse=True)[top_n-1]:.2f}')
    
    ax4.set_xlabel('TF-IDF Score', fontsize=11)
    ax4.set_ylabel('Số lượng câu', fontsize=11)
    ax4.set_title('Phân bố score của các câu', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=9)
    ax4.grid(axis='y', alpha=0.3)
    
    # Điều chỉnh layout
    plt.tight_layout()
    
    # Lưu hình
    output_path = 'results/03_tfidf_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Đã lưu biểu đồ tại: {output_path}")
    
    plt.show()
    
    return sentence_scores, selected_indices

def main():
    # Tạo thư mục results nếu chưa có
    import os
    os.makedirs('results', exist_ok=True)
    
    # Chạy visualization
    sentence_scores, selected_indices = visualize_tfidf(TEXT, top_n=5)
    
    # In kết quả
    print("\n" + "="*70)
    print("CÁC CÂU ĐƯỢC CHỌN")
    print("="*70)
    
    sorted_sentences = sorted(sentence_scores, key=lambda x: x['score'], reverse=True)[:5]
    sorted_sentences = sorted(sorted_sentences, key=lambda x: x['index'])
    
    for item in sorted_sentences:
        print(f"\nCâu {item['index']+1} (Score: {item['score']:.4f}):")
        print(f"  {item['sentence']}")

if __name__ == '__main__':
    main()
