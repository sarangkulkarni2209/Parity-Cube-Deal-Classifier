import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import openai
from time import time
import os
from dotenv import load_dotenv
import json
import re
from collections import Counter
import tiktoken

# Load environment variables
load_dotenv()

# Configure OpenAI
openai.api_key = os.getenv("OPENAI_API_KEY")

class DealClassifierOptimized:
    def __init__(self):
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.categories_df = pd.read_csv(os.path.join(base_path, 'data', 'categories.csv'))
        self.categories = self.categories_df['name'].tolist()
        self.category_embeddings = {}
        self.keyword_rules = self._create_keyword_rules()
        self.encoding = tiktoken.encoding_for_model("gpt-4")
        
    def _create_keyword_rules(self):
        """Create keyword-based rules for category matching"""
        rules = {
            'Electronics': ['laptop', 'phone', 'tablet', 'computer', 'gadget', 'electronic'],
            'Fashion': ['clothing', 'shoes', 'apparel', 'fashion', 'wear', 'dress'],
            'Home & Garden': ['furniture', 'garden', 'home', 'kitchen', 'decor'],
            'Travel': ['flight', 'hotel', 'vacation', 'travel', 'booking'],
            'Food & Dining': ['restaurant', 'food', 'dining', 'meal', 'delivery'],
        }
        return {k: [word.lower() for word in v] for k, v in rules.items()}

    def get_embedding(self, text):
        """Get embedding for text using OpenAI API"""
        response = openai.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding

    def initialize_embeddings(self):
        """Initialize embeddings for all categories"""
        print("Generating category embeddings...")
        for category in self.categories:
            self.category_embeddings[category] = self.get_embedding(category)

    def keyword_match(self, text):
        """Match text against keyword rules"""
        text = text.lower()
        matches = []
        for category, keywords in self.keyword_rules.items():
            if any(keyword in text for keyword in keywords):
                matches.append(category)
        return matches

    def embedding_match(self, text, threshold=0.7):
        """Match text against category embeddings"""
        text_embedding = self.get_embedding(text)
        similarities = {}
        
        for category, category_embedding in self.category_embeddings.items():
            similarity = cosine_similarity(
                np.array(text_embedding).reshape(1, -1),
                np.array(category_embedding).reshape(1, -1)
            )[0][0]
            similarities[category] = similarity
        
        matches = [category for category, score in similarities.items() 
                  if score > threshold]
        return matches

    def classify_deal(self, title, url):
        """Classify a single deal using the optimized approach"""
        start_time = time()
        token_count = len(self.encoding.encode(title + url))
        
        # Try keyword matching first
        keyword_matches = self.keyword_match(title)
        
        # If keyword matching finds categories, use them
        if keyword_matches:
            categories = keyword_matches[:3]  # Limit to top 3
            embedding_api_calls = 0
        else:
            # Fall back to embedding matching
            categories = self.embedding_match(title)
            embedding_api_calls = 1  # One call for the deal title
            
        latency = time() - start_time
        
        return {
            'categories': categories,
            'latency': latency,
            'token_count': token_count,
            'embedding_api_calls': embedding_api_calls
        }

def main():
    # Initialize classifier
    classifier = DealClassifierOptimized()
    classifier.initialize_embeddings()
    
    # Load deals
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    deals_df = pd.read_csv(os.path.join(base_path, 'data', 'deals.csv'))
    
    results = []
    total_tokens = 0
    total_latency = 0
    total_embedding_calls = 0
    
    # Process each deal
    for idx, row in deals_df.iterrows():
        print(f"Processing deal {idx + 1}/{len(deals_df)}")
        result = classifier.classify_deal(row['title'], row['deal_url'])
        
        results.append({
            'deal_id': row['id'],
            'title': row['title'],
            'url': row['url'],
            'predicted_categories': result['categories'],
            'latency': result['latency'],
            'token_count': result['token_count'],
            'embedding_api_calls': result['embedding_api_calls']
        })
        
        total_tokens += result['token_count']
        total_latency += result['latency']
        total_embedding_calls += result['embedding_api_calls']
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Save predictions
    predictions_df = results_df[['deal_id', 'title', 'url', 'predicted_categories']]
    predictions_df.to_csv(os.path.join(base_path, 'optimized_predictions.csv'), index=False)
    
    # Calculate and save metrics
    avg_latency = total_latency / len(results)
    avg_tokens = total_tokens / len(results)
    avg_embedding_calls = total_embedding_calls / len(results)
    
    # Cost calculation
    embedding_cost_per_1k = 0.00002  # text-embedding-3-small rate
    total_embedding_cost = (total_tokens / 1000) * embedding_cost_per_1k
    
    metrics = {
        'total_deals': len(results),
        'total_tokens': total_tokens,
        'average_tokens_per_deal': avg_tokens,
        'total_latency': total_latency,
        'average_latency': avg_latency,
        'total_embedding_calls': total_embedding_calls,
        'average_embedding_calls': avg_embedding_calls,
        'total_cost': total_embedding_cost,
        'estimated_daily_cost_20k': (avg_tokens * 20000 / 1000) * embedding_cost_per_1k,
    }
    
    with open(os.path.join(base_path, 'optimized_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()