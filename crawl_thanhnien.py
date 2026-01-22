#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script crawl dữ liệu từ RSS Thanh Niên
Lấy 20 mẫu mỗi category với keywords trùng nhau nhiều nhất
Output trực tiếp ra Excel với word segmentation
"""

import feedparser
import requests
from bs4 import BeautifulSoup
from collections import Counter
import json
import re
import random
import pandas as pd
from typing import List, Dict, Tuple, Set
import time
import os
from pathlib import Path
from underthesea import word_tokenize
from underthesea import word_tokenize


class ThanhnienRSSCrawler:
    """Crawler cho RSS Thanh Niên"""
    
    def __init__(self):
        self.rss_urls = {
            'kinh-te': 'https://thanhnien.vn/rss/kinh-te.rss',
            'thoi-su': 'https://thanhnien.vn/rss/thoi-su.rss'
        }
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
        # Blacklist keywords để loại bỏ (ví dụ: tin vàng)
        self.blacklist_keywords = {
            'kinh-te': ['vàng', 'vang', 'gold', 'sjc', 'pnj', 'miếng_vàng']
        }
    
    def fetch_rss(self, url: str) -> List[Dict]:
        """Fetch và parse RSS feed"""
        print(f"Đang fetch RSS: {url}")
        feed = feedparser.parse(url)
        articles = []
        
        for entry in feed.entries:
            article = {
                'title': entry.title,
                'link': entry.link,
                'published': entry.get('published', ''),
                'description': entry.get('description', ''),
                'summary': entry.get('summary', '')
            }
            articles.append(article)
        
        print(f"Đã lấy {len(articles)} bài viết")
        return articles
    
    def extract_keywords(self, text: str) -> List[str]:
        """Trích xuất keywords từ text sử dụng underthesea word_tokenize"""
        # Stopwords tiếng Việt cơ bản
        stopwords = {
            'và', 'của', 'có', 'các', 'được', 'từ', 'trong', 'cho', 'để',
            'là', 'một', 'này', 'đã', 'với', 'về', 'theo', 'như', 'khi',
            'những', 'người', 'sau', 'đến', 'việc', 'tại', 'trên', 'ra',
            'nên', 'còn', 'bị', 'lại', 'hay', 'thì', 'sẽ', 'không', 'bởi',
            'đang', 'do', 'vào', 'nếu', 'đây', 'để', 'nhiều', 'nhất', 'đó',
            'này', 'cũng', 'rất', 'đều', 'hoặc', 'nhưng', 'vì', 'nữa',
            'phải', 'trong', 'ngoài', 'giữa', 'chỉ', 'cả', 'toàn'
        }
        
        # QUAN TRỌNG: Decode HTML entities trước (dùng BeautifulSoup)
        soup = BeautifulSoup(text, 'html.parser')
        text = soup.get_text()
        
        # Chuyển về chữ thường
        text = text.lower()
        
        # Word tokenize bằng underthesea
        try:
            words = word_tokenize(text, format="text").split()
        except:
            # Fallback nếu lỗi
            words = text.split()
        
        # Loại bỏ stopwords, từ quá ngắn, và số
        keywords = [
            w for w in words 
            if w not in stopwords 
            and len(w) > 2 
            and not w.isdigit()
            and re.match(r'^[a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ_]+$', w)
        ]
        
        return keywords
    
    def calculate_keyword_frequency(self, articles: List[Dict]) -> Counter:
        """Tính tần suất keywords trong tất cả bài viết"""
        all_keywords = []
        
        for article in articles:
            text = article['title'] + ' ' + article.get('description', '') + ' ' + article.get('summary', '')
            keywords = self.extract_keywords(text)
            all_keywords.extend(keywords)
        
        return Counter(all_keywords)
    
    def calculate_article_keyword_score(self, article: Dict, common_keywords: List[str]) -> int:
        """Tính điểm của bài viết dựa trên số lượng common keywords"""
        text = article['title'] + ' ' + article.get('description', '') + ' ' + article.get('summary', '')
        article_keywords = self.extract_keywords(text)
        
        # Đếm số lượng common keywords xuất hiện
        score = sum(1 for kw in article_keywords if kw in common_keywords)
        return score
    
    def filter_blacklist(self, articles: List[Dict], category: str) -> List[Dict]:
        """Loại bỏ các bài viết chứa blacklist keywords"""
        if category not in self.blacklist_keywords:
            return articles
        
        blacklist = self.blacklist_keywords[category]
        filtered = []
        
        for article in articles:
            text = article['title'] + ' ' + article.get('description', '')
            keywords = self.extract_keywords(text)
            
            # Kiểm tra có chứa blacklist keyword không
            has_blacklist = any(kw in blacklist for kw in keywords)
            
            if not has_blacklist:
                filtered.append(article)
        
        print(f"  Đã loại bỏ {len(articles) - len(filtered)} bài chứa blacklist keywords")
        return filtered
    
    def select_articles_train_test(self, articles: List[Dict], category: str, 
                                   common_keywords_same: List[str], 
                                   common_keywords_other: List[str]) -> Tuple[List[Dict], List[Dict]]:
        """
        Chọn bài viết cho train và test với overlap keywords:
        - Train: 25 bài không gây nhầm lẫn (keywords rõ ràng)
        - Test: 8 bài không nhầm lẫn + 2 bài gây nhầm lẫn
        - Test phải có keywords overlap với train
        """
        # Lọc blacklist trước
        articles = self.filter_blacklist(articles, category)
        
        # Tính điểm cho mỗi bài viết
        for article in articles:
            article['same_category_score'] = self.calculate_article_keyword_score(article, common_keywords_same)
            article['other_category_score'] = self.calculate_article_keyword_score(article, common_keywords_other)
            article['category'] = category
            # Trích xuất keywords của bài này
            text = article['title'] + ' ' + article.get('description', '')
            article['keywords'] = set(self.extract_keywords(text))
        
        # Sắp xếp theo điểm category chính
        sorted_by_same = sorted(articles, key=lambda x: x['same_category_score'], reverse=True)
        
        # Chọn bài không nhầm lẫn (điểm same > other)
        clean_articles = [a for a in sorted_by_same if a['same_category_score'] > a['other_category_score']]
        
        # Train set: 25 bài clean đầu tiên
        train_articles = clean_articles[:25]
        for article in train_articles:
            article['is_confusing'] = False
            article['split'] = 'train'
        
        # Trích xuất tất cả keywords từ train set
        train_keywords = set()
        for article in train_articles:
            train_keywords.update(article['keywords'])
        
        print(f"  Keywords từ train set: {len(train_keywords)} từ unique")
        
        # Test set: Chọn các bài có overlap với train keywords
        remaining_clean = clean_articles[25:]
        
        # Tính overlap score cho các bài clean còn lại
        for article in remaining_clean:
            overlap = article['keywords'].intersection(train_keywords)
            article['overlap_score'] = len(overlap)
        
        # Sắp xếp theo overlap score (ưu tiên bài có nhiều keywords từ train)
        sorted_by_overlap = sorted(remaining_clean, key=lambda x: x['overlap_score'], reverse=True)
        test_clean = sorted_by_overlap[:8]
        
        for article in test_clean:
            article['is_confusing'] = False
            article['split'] = 'test'
        
        # Chọn 2 bài gây nhầm lẫn nhưng vẫn có overlap với train
        confusing_candidates = [a for a in articles if a not in clean_articles[:25+8]]
        
        # Tính overlap cho confusing
        for article in confusing_candidates:
            overlap = article['keywords'].intersection(train_keywords)
            article['overlap_score'] = len(overlap)
        
        # Sắp xếp theo other_score (gây nhầm lẫn) nhưng vẫn có overlap
        sorted_confusing = sorted(
            [a for a in confusing_candidates if a['overlap_score'] > 0],
            key=lambda x: (x['other_category_score'], x['overlap_score']),
            reverse=True
        )
        
        test_confusing = sorted_confusing[:2] if len(sorted_confusing) >= 2 else confusing_candidates[:2]
        
        for article in test_confusing:
            article['is_confusing'] = True
            article['split'] = 'test'
        
        test_articles = test_clean + test_confusing
        
        # In thống kê overlap
        avg_overlap = sum(a['overlap_score'] for a in test_articles) / len(test_articles)
        print(f"  Test set - Trung bình overlap: {avg_overlap:.1f} keywords/bài")
        
        return train_articles, test_articles
    
    def crawl_and_select(self) -> Tuple[Dict[str, List[Dict]], Dict[str, List[Dict]]]:
        """Main function để crawl và chọn bài viết cho train và test"""
        print("=" * 60)
        print("BẮT ĐẦU CRAWL DỮ LIỆU TỪ THANH NIÊN RSS")
        print("=" * 60)
        
        # Fetch tất cả bài viết từ 2 category
        all_data = {}
        for category, url in self.rss_urls.items():
            articles = self.fetch_rss(url)
            all_data[category] = articles
            time.sleep(1)  # Tránh spam server
        
        # Tính tần suất keywords cho mỗi category
        print("\nĐang phân tích keywords...")
        keyword_freq = {}
        for category, articles in all_data.items():
            freq = self.calculate_keyword_frequency(articles)
            keyword_freq[category] = freq
            print(f"Category '{category}': {len(freq)} keywords unique")
            print(f"Top 10 keywords: {freq.most_common(10)}")
        
        # Lấy top common keywords mỗi category (để dễ nhận biết)
        top_n = 50
        common_keywords = {
            category: [kw for kw, count in freq.most_common(top_n)]
            for category, freq in keyword_freq.items()
        }
        
        # Chọn bài viết cho mỗi category (train + test)
        print("\nĐang chọn bài viết...")
        train_data = {}
        test_data = {}
        
        for category, articles in all_data.items():
            other_category = 'thoi-su' if category == 'kinh-te' else 'kinh-te'
            
            train_articles, test_articles = self.select_articles_train_test(
                articles=articles,
                category=category,
                common_keywords_same=common_keywords[category],
                common_keywords_other=common_keywords[other_category]
            )
            
            train_data[category] = train_articles
            test_data[category] = test_articles
            
            # In thông tin
            print(f"\nCategory '{category}':")
            print(f"  - Train: {len(train_articles)} bài (100% clean)")
            test_clean = sum(1 for a in test_articles if not a['is_confusing'])
            test_confusing = sum(1 for a in test_articles if a['is_confusing'])
            print(f"  - Test: {len(test_articles)} bài ({test_clean} clean + {test_confusing} confusing)")
        
        return train_data, test_data
    
    def save_to_excel(self, data: Dict[str, List[Dict]], filename: str):
        """Lưu dữ liệu vào Excel với title đã word_tokenize và label"""
        # Chuẩn bị dữ liệu
        rows = []
        for category, articles in data.items():
            for article in articles:
                # Clean title (loại bỏ HTML entities)
                title = self.clean_html(article['title'])
                
                # Word tokenize title
                try:
                    title_segmented = word_tokenize(title, format="text")
                except:
                    title_segmented = title
                
                rows.append({
                    'title': title_segmented,
                    'label': category
                })
        
        print(f"Tổng số bài viết: {len(rows)}")
        
        # Trộn dữ liệu
        print("Đang trộn dữ liệu...")
        random.shuffle(rows)
        
        # Tạo DataFrame
        df = pd.DataFrame(rows)
        
        # Xuất ra Excel
        print(f"Đang xuất ra file: {filename}")
        df.to_excel(filename, index=False, sheet_name='Data')
        
        print(f"✓ Đã lưu vào: {filename}")
        
        # Thống kê
        print(f"  Thống kê: {dict(df['label'].value_counts())}")
        
        return filename
    
    def clean_html(self, text: str) -> str:
        """Loại bỏ HTML tags và decode HTML entities"""
        # Parse HTML
        soup = BeautifulSoup(text, 'html.parser')
        # Lấy text thuần
        text = soup.get_text()
        # Loại bỏ khoảng trắng thừa
        text = re.sub(r'\s+', ' ', text).strip()
        return text


def main():
    """Hàm main"""
    print("\n" + "=" * 60)
    print("THANH NIÊN RSS CRAWLER")
    print("=" * 60)
    
    # Tạo folder data nếu chưa có
    Path('data').mkdir(exist_ok=True)
    
    crawler = ThanhnienRSSCrawler()
    
    # Crawl và chọn bài viết
    train_data, test_data = crawler.crawl_and_select()
    
    # Lưu train set
    print("\n" + "=" * 60)
    print("TẠO TRAIN SET")
    print("=" * 60)
    crawler.save_to_excel(train_data, 'data/train.xlsx')
    
    # Lưu test set
    print("\n" + "=" * 60)
    print("TẠO TEST SET")
    print("=" * 60)
    crawler.save_to_excel(test_data, 'data/test.xlsx')
    
    # In tổng kết
    print("\n" + "=" * 60)
    print("TỔNG KẾT:")
    print("=" * 60)
    
    print("\nTRAIN SET (50 mẫu):")
    for category, articles in train_data.items():
        print(f"  - {category}: {len(articles)} bài (100% clean)")
    
    print("\nTEST SET (20 mẫu):")
    for category, articles in test_data.items():
        clean_count = sum(1 for a in articles if not a['is_confusing'])
        confusing_count = sum(1 for a in articles if a['is_confusing'])
        print(f"  - {category}: {len(articles)} bài ({clean_count} clean + {confusing_count} confusing)")
    
    print("\n✅ Hoàn thành!")
    print("   - Train: data/train.xlsx")
    print("   - Test: data/test.xlsx")


if __name__ == '__main__':
    main()
