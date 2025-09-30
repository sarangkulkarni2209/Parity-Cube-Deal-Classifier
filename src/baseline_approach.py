import pandas as pd
import openai
from time import time
import os
from dotenv import load_dotenv
import tiktoken
import json

# Load environment variables
load_dotenv()

# Configure OpenAI
openai.api_key = os.getenv("OPENAI_API_KEY")

def count_tokens(text):
    """Count tokens in text using tiktoken"""
    encoding = tiktoken.encoding_for_model("gpt-4")
    return len(encoding.encode(text))

def classify_deal(title, url, categories):
    """Classify a single deal using OpenAI API"""
    prompt = f"""Given a deal with title and URL, classify it into appropriate categories from the provided list.
    
    Deal Title: {title}
    Deal URL: {url}
    
    Available Categories:
    {categories}
    
    Return only the category names as a JSON array. Choose up to 3 most relevant categories."""
    
    start_time = time()
    token_count = count_tokens(prompt)
    
    try:
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "system", "content": "You are a deal classifier. Return only JSON array of categories."},
                     {"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=150
        )
        
        latency = time() - start_time
        completion_tokens = response.usage.completion_tokens
        total_tokens = response.usage.total_tokens
        
        # Parse categories from response
        categories = json.loads(response.choices[0].message.content)
        
        return {
            'categories': categories,
            'latency': latency,
            'prompt_tokens': token_count,
            'completion_tokens': completion_tokens,
            'total_tokens': total_tokens
        }
    except Exception as e:
        print(f"Error classifying deal: {e}")
        return None

def main():
    # Load data
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    deals_df = pd.read_csv(os.path.join(base_path, 'data', 'deals.csv'))
    categories_df = pd.read_csv(os.path.join(base_path, 'data', 'categories.csv'))
    categories_list = categories_df['name'].tolist()
    
    results = []
    total_tokens = 0
    total_latency = 0
    
    # Process each deal
    for idx, row in deals_df.iterrows():
        print(f"Processing deal {idx + 1}/{len(deals_df)}")
        result = classify_deal(row['title'], row['deal_url'], categories_list)
        
        if result:
            results.append({
                'deal_id': row['id'],
                'title': row['title'],
                'url': row['url'],
                'predicted_categories': result['categories'],
                'latency': result['latency'],
                'total_tokens': result['total_tokens']
            })
            total_tokens += result['total_tokens']
            total_latency += result['latency']
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Save predictions
    predictions_df = results_df[['deal_id', 'title', 'url', 'predicted_categories']]
    predictions_df.to_csv(os.path.join(base_path, 'baseline_predictions.csv'), index=False)
    
    # Calculate and save metrics
    avg_latency = total_latency / len(results)
    avg_tokens = total_tokens / len(results)
    cost_per_1k_tokens = 0.03  # GPT-4 rate
    total_cost = (total_tokens / 1000) * cost_per_1k_tokens
    
    metrics = {
        'total_deals': len(results),
        'total_tokens': total_tokens,
        'average_tokens_per_deal': avg_tokens,
        'total_latency': total_latency,
        'average_latency': avg_latency,
        'total_cost': total_cost,
        'estimated_daily_cost_20k': (avg_tokens * 20000 / 1000) * cost_per_1k_tokens,
    }
    
    with open(os.path.join(base_path, 'baseline_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()