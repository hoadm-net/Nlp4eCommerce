#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Trực quan hóa kết quả phân loại của các nhóm
So sánh với ground truth từ test set
"""

import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np


def load_ground_truth():
    """Load ground truth từ test.xlsx"""
    df = pd.read_excel('data/true_label.xlsx')
    # Convert label sang số: 0=kinh-te, 1=thoi-su
    ground_truth = [0 if label == 'kinh-te' else 1 for label in df['label']]
    titles = df['title'].tolist()
    return ground_truth, titles


def load_submissions():
    """Load kết quả từ file submission.txt"""
    submissions = {}
    with open('data/submission.txt', 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            team = parts[0]
            predictions = [int(p) for p in parts[1:]]
            submissions[team] = predictions
    return submissions


def calculate_accuracy(predictions, ground_truth):
    """Tính accuracy"""
    correct = sum(1 for p, g in zip(predictions, ground_truth) if p == g)
    return correct / len(ground_truth)


def visualize_results():
    """Trực quan hóa kết quả"""
    print("\n" + "=" * 60)
    print("TRỰC QUAN HÓA KẾT QUẢ PHÂN LOẠI CỦA CÁC NHÓM")
    print("=" * 60)
    
    # Load dữ liệu
    ground_truth, titles = load_ground_truth()
    submissions = load_submissions()
    
    print(f"\nĐã load {len(submissions)} nhóm")
    print(f"Số câu hỏi: {len(ground_truth)}")
    
    # Tính accuracy cho mỗi nhóm
    results = []
    for team, predictions in submissions.items():
        acc = calculate_accuracy(predictions, ground_truth)
        correct = int(acc * len(ground_truth))
        results.append({
            'team': team,
            'accuracy': acc,
            'correct': correct,
            'wrong': len(ground_truth) - correct
        })
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('accuracy', ascending=False)
    
    # In bảng xếp hạng
    print("\n" + "=" * 60)
    print("BẢNG XẾP HẠNG")
    print("=" * 60)
    print(f"{'Hạng':<6} {'Nhóm':<12} {'Accuracy':<12} {'Đúng/Tổng':<12}")
    print("-" * 60)
    for idx, row in results_df.iterrows():
        rank = list(results_df.index).index(idx) + 1
        marker = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "
        print(f"{marker} #{rank:<3} {row['team']:<12} {row['accuracy']:.1%}        {row['correct']}/20")
    
    # VẼ BIỂU ĐỒ
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Biểu đồ cột - Accuracy của từng nhóm
    ax1 = plt.subplot(2, 2, 1)
    colors = ['#2ecc71' if acc >= 0.8 else '#f39c12' if acc >= 0.7 else '#e74c3c' 
              for acc in results_df['accuracy']]
    bars = ax1.bar(range(len(results_df)), results_df['accuracy'], color=colors)
    ax1.set_xlabel('Nhóm', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Accuracy của từng nhóm', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(results_df)))
    ax1.set_xticklabels(results_df['team'], rotation=45, ha='right')
    ax1.axhline(y=0.8, color='red', linestyle='--', label='Baseline (80%)')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Thêm giá trị lên đầu cột
    for i, (bar, acc) in enumerate(zip(bars, results_df['accuracy'])):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.0%}',
                ha='center', va='bottom', fontsize=8)
    
    # 2. Histogram phân bố accuracy
    ax2 = plt.subplot(2, 2, 2)
    ax2.hist(results_df['accuracy'], bins=10, color='#3498db', edgecolor='black')
    ax2.set_xlabel('Accuracy', fontsize=12)
    ax2.set_ylabel('Số nhóm', fontsize=12)
    ax2.set_title('Phân bố Accuracy', fontsize=14, fontweight='bold')
    ax2.axvline(x=results_df['accuracy'].mean(), color='red', linestyle='--', 
                label=f'Trung bình: {results_df["accuracy"].mean():.1%}')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Heatmap - Câu nào các nhóm hay sai
    ax3 = plt.subplot(2, 2, 3)
    
    # Tạo ma trận: mỗi hàng là 1 nhóm, mỗi cột là 1 câu
    matrix = []
    for team in results_df['team']:
        predictions = submissions[team]
        # 1 = đúng, 0 = sai
        row = [1 if p == g else 0 for p, g in zip(predictions, ground_truth)]
        matrix.append(row)
    
    matrix = np.array(matrix)
    
    # Vẽ heatmap
    sns.heatmap(matrix, cmap='RdYlGn', cbar_kws={'label': 'Đúng/Sai'},
                xticklabels=[f'{i+1}' for i in range(20)],
                yticklabels=results_df['team'].tolist(),
                ax=ax3)
    ax3.set_xlabel('Câu hỏi', fontsize=12)
    ax3.set_ylabel('Nhóm', fontsize=12)
    ax3.set_title('Ma trận Đúng/Sai (Xanh=Đúng, Đỏ=Sai)', fontsize=14, fontweight='bold')
    
    # 4. Câu nào khó nhất (nhiều nhóm sai nhất)
    ax4 = plt.subplot(2, 2, 4)
    
    # Đếm số nhóm sai ở mỗi câu
    wrong_counts = []
    for i in range(len(ground_truth)):
        wrong = sum(1 for team in submissions.values() if team[i] != ground_truth[i])
        wrong_counts.append(wrong)
    
    bars = ax4.barh(range(20), wrong_counts, color='#e74c3c')
    ax4.set_ylabel('Câu hỏi', fontsize=12)
    ax4.set_xlabel('Số nhóm sai', fontsize=12)
    ax4.set_title('Câu nào khó nhất?', fontsize=14, fontweight='bold')
    ax4.set_yticks(range(20))
    ax4.set_yticklabels([f'Câu {i+1}' for i in range(20)])
    ax4.invert_yaxis()
    ax4.grid(axis='x', alpha=0.3)
    
    # Thêm giá trị
    for i, (bar, count) in enumerate(zip(bars, wrong_counts)):
        width = bar.get_width()
        ax4.text(width, bar.get_y() + bar.get_height()/2.,
                f' {count}',
                ha='left', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('results/visualization.png', dpi=150, bbox_inches='tight')
    print(f"\n✅ Đã lưu biểu đồ vào: results/visualization.png")
    plt.show()
    
    # Phân tích câu khó
    print("\n" + "=" * 60)
    print("PHÂN TÍCH CÂU KHÓ")
    print("=" * 60)
    
    # Top 5 câu khó nhất
    difficult_questions = sorted(enumerate(wrong_counts), key=lambda x: x[1], reverse=True)[:5]
    
    print("\nTop 5 câu nhiều nhóm sai nhất:")
    for idx, (q_idx, wrong_count) in enumerate(difficult_questions, 1):
        label = "kinh-te" if ground_truth[q_idx] == 0 else "thoi-su"
        title = titles[q_idx][:60]
        print(f"{idx}. Câu {q_idx+1}: {wrong_count}/20 nhóm sai")
        print(f"   Nhãn: {label}")
        print(f"   Tiêu đề: {title}...")
        print()
    
    # Thống kê tổng quan
    print("\n" + "=" * 60)
    print("THỐNG KÊ TỔNG QUAN")
    print("=" * 60)
    print(f"Accuracy cao nhất: {results_df['accuracy'].max():.1%}")
    print(f"Accuracy thấp nhất: {results_df['accuracy'].min():.1%}")
    print(f"Accuracy trung bình: {results_df['accuracy'].mean():.1%}")
    print(f"Độ lệch chuẩn: {results_df['accuracy'].std():.1%}")
    
    # Phân loại nhóm
    excellent = len(results_df[results_df['accuracy'] >= 0.85])
    good = len(results_df[(results_df['accuracy'] >= 0.75) & (results_df['accuracy'] < 0.85)])
    average = len(results_df[(results_df['accuracy'] >= 0.65) & (results_df['accuracy'] < 0.75)])
    poor = len(results_df[results_df['accuracy'] < 0.65])
    
    print(f"\nPhân loại nhóm:")
    print(f"  - Xuất sắc (≥85%): {excellent} nhóm")
    print(f"  - Tốt (75-84%): {good} nhóm")
    print(f"  - Trung bình (65-74%): {average} nhóm")
    print(f"  - Cần cải thiện (<65%): {poor} nhóm")


if __name__ == '__main__':
    visualize_results()
