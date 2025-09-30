import pandas as pd
import json
from collections import defaultdict
import re
from time import time
import os
from datetime import datetime

class KeywordClassifier:
    def __init__(self):
        categories_path = os.path.join(os.path.dirname(__file__), '../data/categories.csv')
        self.categories_df = pd.read_csv(categories_path)
        self.category_rules = self._create_category_rules()
        
    def _create_category_rules(self):
        keyword_rules = {
            'Mobile Phones': [
                'phone', 'smartphone', 'iphone', 'samsung', 'redmi', 'oneplus', 
                'mobile', 'android', 'ios', '5g', '4g'
            ],
            'Electronics': [
                'tv', 'laptop', 'computer', 'tablet', 'camera', 'headphone', 
                'speaker', 'charger', 'wireless', 'bluetooth', 'electronic',
                'led', 'lcd', 'smart', 'device', 'gadget', 'gaming'
            ],
            'Fashion': [
                'shirt', 'dress', 'pant', 'jean', 'shoe', 'clothing', 'wear',
                'fashion', 'apparel', 'kurta', 'ethnic', 'western', 'suit',
                'casual', 'formal', 'traditional'
            ],
            'Furniture': [
                'chair', 'table', 'desk', 'sofa', 'bed', 'furniture', 'cabinet',
                'storage', 'shelf', 'drawer', 'ergonomic'
            ],
            'Food Delivery': [
                'food', 'meal', 'restaurant', 'dinner', 'lunch', 'breakfast',
                'delivery', 'dining', 'cuisine', 'menu', 'cook', 'fresh'
            ],
            'Kitchen Appliances': [
                'kitchen', 'appliance', 'mixer', 'grinder', 'refrigerator',
                'fridge', 'oven', 'microwave', 'cooker', 'stove', 'dishwasher'
            ],
            'Sports & Fitness': [
                'sport', 'fitness', 'gym', 'exercise', 'workout', 'training',
                'yoga', 'athletic', 'running', 'cycling', 'equipment'
            ],
            'Exercise & Gym': [
                'gym', 'exercise', 'fitness', 'workout', 'training', 'weight',
                'cardio', 'strength', 'muscle', 'equipment'
            ],
            'Vehicle Accessories': [
                'car', 'bike', 'vehicle', 'auto', 'motorcycle', 'accessory',
                'part', 'cover', 'mount', 'holder', 'charger'
            ]
        }
        return {
            category: [kw.lower() for kw in keywords]
            for category, keywords in keyword_rules.items()
        }
    
    def _preprocess_text(self, text):
        if not isinstance(text, str):
            text = str(text)
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return text
    
    def classify_deal(self, title, url):
        start_time = time()
        processed_title = self._preprocess_text(title)
        processed_url = self._preprocess_text(url)
        category_matches = defaultdict(int)
        for category, keywords in self.category_rules.items():
            for keyword in keywords:
                if keyword in processed_title:
                    category_matches[category] += 2
                if keyword in processed_url:
                    category_matches[category] += 1
        sorted_matches = sorted(
            category_matches.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        top_categories = [
            category for category, count in sorted_matches[:3] 
            if count > 0
        ]
        latency = time() - start_time
        return {
            'categories': top_categories,
            'latency': latency
        }

def main():
    classifier = KeywordClassifier()
    deals_path = os.path.join(os.path.dirname(__file__), '../data/deals.csv')
    deals_df = pd.read_csv(deals_path)
    results = []
    total_latency = 0
    for idx, row in deals_df.iterrows():
        print(f"Processing deal {idx + 1}/{len(deals_df)}")
        result = classifier.classify_deal(row['title'], row['deal_url'])
        results.append({
            'deal_id': row['id'],
            'title': row['title'],
            'url': row['deal_url'],
            'predicted_categories': result['categories'],
            'latency': result['latency']
        })
        total_latency += result['latency']
    results_df = pd.DataFrame(results)
    
    # Create Output folder if not exists
    output_dir = os.path.join(os.path.dirname(__file__), 'Output')
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    predictions_path = os.path.join(output_dir, f'keyword_predictions_{timestamp}.csv')
    predictions_df = results_df[['deal_id', 'title', 'url', 'predicted_categories']]
    predictions_df.to_csv(predictions_path, index=False)
    
    avg_latency = total_latency / len(results) if results else 0
    metrics = {
        'total_deals': len(results),
        'total_latency': total_latency,
        'average_latency': avg_latency,
        'estimated_daily_latency_20k': avg_latency * 20000,
    }
    metrics_path = os.path.join(output_dir, f'keyword_metrics_{timestamp}.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("\nSample Predictions:")
    print(predictions_df.head())
    print("\nMetrics:")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
