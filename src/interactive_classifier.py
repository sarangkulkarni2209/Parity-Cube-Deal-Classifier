import pandas as pd
import numpy as np
from time import time
import os
from pathlib import Path
import json
import logging
from typing import List, Dict, Optional
import re
from collections import defaultdict
import click
from rich.console import Console
from rich.table import Table
from rich import print as rprint
from rich.progress import track
import tiktoken

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DealClassifier:
    def __init__(self):
        """Initialize the classifier with different classification approaches"""
        self.console = Console()
        self.keyword_rules = {
            'Mobile Phones': ['phone', 'mobile', 'smartphone', 'iphone', 'android', 'samsung'],
            'Electronics': ['electronics', 'gadget', 'device', 'charger', 'tv', 'laptop'],
            'Fashion': ['fashion', 'clothing', 'wear', 'dress', 'shirt', 'pant', 'shoe'],
            'Home & Kitchen': ['kitchen', 'home', 'appliance', 'cookware', 'furniture'],
            'Beauty': ['beauty', 'makeup', 'skincare', 'haircare', 'grooming'],
            'Sports & Fitness': ['sport', 'fitness', 'exercise', 'gym', 'workout'],
            'Books': ['book', 'ebook', 'kindle', 'reading', 'magazine'],
            'Toys & Games': ['toy', 'game', 'play', 'gaming', 'console'],
            'Health': ['health', 'wellness', 'medical', 'medicine', 'vitamin'],
            'Food': ['food', 'grocery', 'snack', 'beverage', 'drink']
        }
        
        # Compile regex patterns for keyword matching
        self.patterns = {}
        for category, keywords in self.keyword_rules.items():
            pattern = r'\b(' + '|'.join(keywords) + r')\b'
            self.patterns[category] = re.compile(pattern, re.IGNORECASE)
    
    def keyword_classify(self, title: str, url: str) -> List[str]:
        """Classify using keyword matching"""
        category_matches = defaultdict(int)
        
        # Check title and URL against patterns
        for category, pattern in self.patterns.items():
            # Title matches (weight = 2)
            title_matches = len(pattern.findall(title))
            if title_matches > 0:
                category_matches[category] += title_matches * 2
            
            # URL matches (weight = 1)
            url_matches = len(pattern.findall(url))
            if url_matches > 0:
                category_matches[category] += url_matches
        
        # Get top 3 categories
        return [cat for cat, _ in sorted(category_matches.items(), 
                                       key=lambda x: x[1], 
                                       reverse=True)[:3]]
    
    def embedding_classify(self, title: str, url: str) -> List[str]:
        """Classify using embeddings similarity"""
        # This is a placeholder. In a real implementation, you would:
        # 1. Generate embeddings for the input text
        # 2. Compare with cached category embeddings
        # 3. Return top matching categories
        return self.keyword_classify(title, url)  # Fallback to keyword for demo
    
    def hybrid_classify(self, title: str, url: str) -> List[str]:
        """Classify using both keyword and embedding approaches"""
        # Get predictions from both methods
        keyword_cats = self.keyword_classify(title, url)
        embedding_cats = self.embedding_classify(title, url)
        
        # Combine and deduplicate while preserving order
        seen = set()
        combined = []
        for cat in keyword_cats + embedding_cats:
            if cat not in seen:
                seen.add(cat)
                combined.append(cat)
        
        return combined[:3]  # Return top 3

    def classify_deals(self, deals: pd.DataFrame, method: str = 'keyword',
                      deal_indices: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Classify multiple deals using the specified method
        
        Args:
            deals: DataFrame containing deals
            method: Classification method ('keyword', 'embedding', or 'hybrid')
            deal_indices: Optional list of deal indices to classify
        """
        if deal_indices is not None:
            deals = deals.iloc[deal_indices].copy()
        else:
            deals = deals.copy()
        
        results = []
        total_latency = 0
        
        classify_method = {
            'keyword': self.keyword_classify,
            'embedding': self.embedding_classify,
            'hybrid': self.hybrid_classify
        }[method]
        
        for idx, row in track(deals.iterrows(), 
                            description=f"Processing deals using {method} method",
                            total=len(deals)):
            start_time = time()
            
            categories = classify_method(row['title'], row['deal_url'])
            latency = time() - start_time
            
            results.append({
                'deal_id': row['id'],
                'title': row['title'],
                'url': row['deal_url'],
                'predicted_categories': categories,
                'latency': latency
            })
            
            total_latency += latency
        
        results_df = pd.DataFrame(results)
        
        # Calculate metrics
        metrics = {
            'total_deals': len(results),
            'total_latency': total_latency,
            'avg_latency': total_latency / len(results),
            'method': method
        }
        
        return results_df, metrics

def display_deals(deals: pd.DataFrame):
    """Display deals in a pretty table"""
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Index", style="dim")
    table.add_column("ID")
    table.add_column("Title")
    
    for idx, (_, row) in enumerate(deals.iterrows()):
        table.add_row(str(idx), str(row['id']), row['title'])
    
    Console().print(table)

def save_results(results: pd.DataFrame, metrics: dict, method: str):
    """Save classification results and metrics"""
    base_path = Path(__file__).parent.parent
    
    # Save predictions
    output_path = base_path / f'{method}_predictions.csv'
    results.to_csv(output_path, index=False)
    
    # Save metrics
    metrics_path = base_path / f'{method}_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Results saved to {output_path}")
    logger.info(f"Metrics saved to {metrics_path}")
    
    # Display metrics
    rprint("\n[bold green]Classification Metrics:[/bold green]")
    for key, value in metrics.items():
        rprint(f"[yellow]{key}:[/yellow] {value}")

@click.command()
@click.option('--method', type=click.Choice(['keyword', 'embedding', 'hybrid']),
              default='keyword', help='Classification method to use')
@click.option('--sample', type=int, default=None,
              help='Number of random deals to classify (default: all)')
def main(method: str, sample: Optional[int]):
    """Interactive deal classification tool"""
    try:
        # Initialize classifier
        classifier = DealClassifier()
        console = Console()
        
        # Load deals
        base_path = Path(__file__).parent.parent
        deals_df = pd.read_csv(base_path / 'data' / 'deals.csv')
        
        # Display available deals
        console.print("\n[bold]Available Deals:[/bold]")
        display_deals(deals_df)
        
        # Get user input for deal selection
        if sample:
            deal_indices = np.random.choice(len(deals_df), 
                                          size=min(sample, len(deals_df)), 
                                          replace=False)
        else:
            console.print("\n[bold yellow]Enter deal indices to classify (comma-separated, or press Enter for all):[/bold yellow]")
            indices_input = input().strip()
            if indices_input:
                deal_indices = [int(idx) for idx in indices_input.split(',')]
            else:
                deal_indices = None
        
        # Classify deals
        results_df, metrics = classifier.classify_deals(deals_df, method, deal_indices)
        
        # Save and display results
        save_results(results_df, metrics, method)
        
        # Display sample predictions
        console.print("\n[bold green]Sample Predictions:[/bold green]")
        display_table = Table(show_header=True, header_style="bold magenta")
        display_table.add_column("Deal ID")
        display_table.add_column("Title")
        display_table.add_column("Categories")
        
        for _, row in results_df.head().iterrows():
            display_table.add_row(
                str(row['deal_id']),
                row['title'],
                ', '.join(row['predicted_categories'])
            )
        
        console.print(display_table)
        
    except Exception as e:
        logger.error(f"Error occurred: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()