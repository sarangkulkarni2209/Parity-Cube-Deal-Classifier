import pandas as pd
import numpy as np
from time import time
import os
from pathlib import Path
import json
import logging
from typing import List, Dict, Optional
from sklearn.metrics.pairwise import cosine_similarity
import openai
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich import print as rprint
from rich.progress import track
import asyncio
import tiktoken

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EmbeddingClassifier:
    def __init__(self):
        """Initialize the embedding-based classifier"""
        # Load environment variables
        load_dotenv()
        
        # Initialize OpenAI
        openai.api_key = os.getenv("OPENAI_API_KEY")
        self.console = Console()
        
        # Initialize tokenizer for token counting
        self.tokenizer = tiktoken.encoding_for_model("gpt-4")
        
        # Classification prompt template
        self.prompt_template = """Analyze the following product deal and categorize it into the most relevant categories.

Deal Title: {title}
Deal URL: {url}

Available Categories:
{categories}

Instructions:
1. Analyze the deal's title and URL
2. Choose up to 3 most relevant categories
3. Return only the category names as a JSON array
4. Consider both explicit and implicit category matches
5. Use context clues from the URL if title is ambiguous

Response Format: ["Category1", "Category2", "Category3"]"""

    def load_categories(self) -> pd.DataFrame:
        """Load and prepare category data"""
        base_path = Path(__file__).parent.parent
        categories_df = pd.read_csv(base_path / 'data' / 'categories.csv')
        return categories_df

    async def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using OpenAI API"""
        try:
            response = await openai.embeddings.create(
                model="text-embedding-3-small",
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return None

    async def generate_category_embeddings(self, categories: List[str]) -> Dict[str, List[float]]:
        """Generate embeddings for all categories"""
        category_embeddings = {}
        for category in track(categories, description="Generating category embeddings"):
            embedding = await self.get_embedding(category)
            if embedding:
                category_embeddings[category] = embedding
        return category_embeddings

    def find_similar_categories(self, 
                              text_embedding: List[float], 
                              category_embeddings: Dict[str, List[float]], 
                              top_n: int = 3) -> List[str]:
        """Find most similar categories using cosine similarity"""
        similarities = {}
        for category, cat_embedding in category_embeddings.items():
            similarity = cosine_similarity(
                np.array(text_embedding).reshape(1, -1),
                np.array(cat_embedding).reshape(1, -1)
            )[0][0]
            similarities[category] = similarity
        
        return sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:top_n]

    async def classify_with_gpt(self, 
                              title: str, 
                              url: str, 
                              categories: List[str]) -> List[str]:
        """Classify using GPT-4 with specific prompt"""
        try:
            # Prepare prompt
            categories_text = "\n".join(f"- {cat}" for cat in categories)
            prompt = self.prompt_template.format(
                title=title,
                url=url,
                categories=categories_text
            )
            
            # Count tokens
            token_count = len(self.tokenizer.encode(prompt))
            
            # Get completion
            response = await openai.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are a product categorization expert."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=100
            )
            
            # Parse response
            categories = json.loads(response.choices[0].message.content)
            return categories, token_count
            
        except Exception as e:
            logger.error(f"Error in GPT classification: {e}")
            return [], 0

    async def classify_deal(self, 
                          title: str, 
                          url: str, 
                          category_embeddings: Dict[str, List[float]], 
                          all_categories: List[str]) -> Dict:
        """Classify a single deal using both embeddings and GPT"""
        start_time = time()
        
        # Get embedding for the deal
        deal_text = f"{title} {url}"
        deal_embedding = await self.get_embedding(deal_text)
        
        # Get similar categories using embeddings
        similar_cats = self.find_similar_categories(deal_embedding, category_embeddings)
        embedding_categories = [cat for cat, _ in similar_cats]
        
        # Use GPT for final classification
        gpt_categories, token_count = await self.classify_with_gpt(title, url, all_categories)
        
        # Combine results
        latency = time() - start_time
        
        return {
            'embedding_categories': embedding_categories,
            'gpt_categories': gpt_categories,
            'final_categories': list(set(embedding_categories + gpt_categories))[:3],
            'latency': latency,
            'token_count': token_count
        }

    async def process_deals(self, deals: pd.DataFrame, sample_size: Optional[int] = None):
        """Process multiple deals"""
        try:
            # Load categories
            categories_df = self.load_categories()
            all_categories = categories_df['name'].tolist()
            
            # Generate category embeddings
            logger.info("Generating category embeddings...")
            category_embeddings = await self.generate_category_embeddings(all_categories)
            
            # Sample deals if requested
            if sample_size:
                deals = deals.sample(n=min(sample_size, len(deals)))
            
            results = []
            total_tokens = 0
            total_latency = 0
            
            # Process each deal
            for idx, row in track(deals.iterrows(), description="Processing deals"):
                result = await self.classify_deal(
                    row['title'],
                    row['deal_url'],
                    category_embeddings,
                    all_categories
                )
                
                results.append({
                    'deal_id': row['id'],
                    'title': row['title'],
                    'url': row['deal_url'],
                    'embedding_categories': result['embedding_categories'],
                    'gpt_categories': result['gpt_categories'],
                    'final_categories': result['final_categories'],
                    'latency': result['latency'],
                    'token_count': result['token_count']
                })
                
                total_tokens += result['token_count']
                total_latency += result['latency']
            
            # Create results DataFrame
            results_df = pd.DataFrame(results)
            
            # Calculate metrics
            metrics = {
                'total_deals': len(results),
                'total_tokens': total_tokens,
                'total_latency': total_latency,
                'avg_tokens_per_deal': total_tokens / len(results),
                'avg_latency_per_deal': total_latency / len(results),
                'estimated_cost': (total_tokens / 1000) * 0.03  # $0.03 per 1K tokens
            }
            
            return results_df, metrics
            
        except Exception as e:
            logger.error(f"Error processing deals: {e}")
            raise

def save_results(results_df: pd.DataFrame, metrics: Dict, base_path: Path):
    """Save results and metrics to files"""
    # Save predictions
    output_path = base_path / 'embedding_predictions.csv'
    results_df.to_csv(output_path, index=False)
    
    # Save metrics
    metrics_path = base_path / 'embedding_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Results saved to {output_path}")
    logger.info(f"Metrics saved to {metrics_path}")

def display_results(results_df: pd.DataFrame, metrics: Dict):
    """Display sample results and metrics"""
    console = Console()
    
    # Display sample predictions
    console.print("\n[bold green]Sample Predictions:[/bold green]")
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Deal ID")
    table.add_column("Title")
    table.add_column("Embedding Categories")
    table.add_column("GPT Categories")
    table.add_column("Final Categories")
    
    for _, row in results_df.head().iterrows():
        table.add_row(
            str(row['deal_id']),
            row['title'],
            ', '.join(row['embedding_categories']),
            ', '.join(row['gpt_categories']),
            ', '.join(row['final_categories'])
        )
    
    console.print(table)
    
    # Display metrics
    console.print("\n[bold green]Classification Metrics:[/bold green]")
    metrics_table = Table(show_header=False)
    metrics_table.add_column("Metric")
    metrics_table.add_column("Value")
    
    for key, value in metrics.items():
        metrics_table.add_row(
            f"[yellow]{key}[/yellow]",
            f"{value:.4f}" if isinstance(value, float) else str(value)
        )
    
    console.print(metrics_table)

async def main():
    try:
        # Initialize classifier
        classifier = EmbeddingClassifier()
        
        # Load deals
        base_path = Path(__file__).parent.parent
        deals_df = pd.read_csv(base_path / 'data' / 'deals.csv')
        
        # Process deals
        logger.info("Processing deals...")
        results_df, metrics = await classifier.process_deals(deals_df, sample_size=10)
        
        # Save results
        save_results(results_df, metrics, base_path)
        
        # Display results
        display_results(results_df, metrics)
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())