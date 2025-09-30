import pandas as pd
import numpy as np
from time import time
import os
from pathlib import Path
import json
import logging
from typing import List, Dict, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.table import Table
from rich import print as rprint
from rich.progress import track
import ollama
import asyncio

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FreeEmbeddingClassifier:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the embedding-based classifier using free models
        
        Args:
            model_name: Name of the sentence-transformers model to use
                      Default is 'all-MiniLM-L6-v2' which is fast and effective
        """
        # Initialize sentence transformer model
        self.embedding_model = SentenceTransformer(model_name)
        self.console = Console()
        
        # Classification prompt template
        self.prompt_template = """You are a product deal classifier. Given a deal title and URL, classify it into relevant categories.

Deal Title: {title}
Deal URL: {url}

Available Categories:
{categories}

Task:
1. Analyze the deal's title and URL carefully
2. Choose up to 3 most relevant categories from the list
3. Return ONLY a JSON array of category names
4. Consider both direct and indirect category matches
5. Use URL context if title is unclear

Return format must be exactly: ["Category1", "Category2", "Category3"]"""

    def load_categories(self) -> pd.DataFrame:
        """Load and prepare category data"""
        base_path = Path(__file__).parent.parent
        categories_df = pd.read_csv(base_path / 'data' / 'categories.csv')
        return categories_df

    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text using Sentence Transformers"""
        try:
            return self.embedding_model.encode(text, convert_to_numpy=True)
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return None

    def generate_category_embeddings(self, categories: List[str]) -> Dict[str, np.ndarray]:
        """Generate embeddings for all categories"""
        category_embeddings = {}
        for category in track(categories, description="Generating category embeddings"):
            embedding = self.get_embedding(category)
            if embedding is not None:
                category_embeddings[category] = embedding
        return category_embeddings

    def find_similar_categories(self, 
                              text_embedding: np.ndarray, 
                              category_embeddings: Dict[str, np.ndarray], 
                              top_n: int = 3) -> List[str]:
        """Find most similar categories using cosine similarity"""
        similarities = {}
        for category, cat_embedding in category_embeddings.items():
            similarity = cosine_similarity(
                text_embedding.reshape(1, -1),
                cat_embedding.reshape(1, -1)
            )[0][0]
            similarities[category] = similarity
        
        return sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:top_n]

    def classify_with_ollama(self, 
                           title: str, 
                           url: str, 
                           categories: List[str]) -> List[str]:
        """Classify using Ollama's deepseek model"""
        try:
            # Prepare prompt
            categories_text = "\n".join(f"- {cat}" for cat in categories)
            prompt = self.prompt_template.format(
                title=title,
                url=url,
                categories=categories_text
            )
            
            # Get completion from Ollama
            # First check if model exists, if not pull it
            try:
                ollama.pull('deepseek-r1:1.5b')
            except Exception as e:
                logger.error("Failed to pull deepseek-r1:1.5b model. Please ensure Ollama is installed and running.")
                return []
            
            response = ollama.chat(
                model='deepseek-r1:1.5b',
                messages=[
                    {'role': 'system', 'content': 'You are a product categorization expert.'},
                    {'role': 'user', 'content': prompt}
                ]
            )
            
            try:
                # Parse response - expecting JSON array
                categories = json.loads(response['message']['content'])
                return categories
            except json.JSONDecodeError:
                # Fallback: try to extract categories from non-JSON response
                content = response['message']['content']
                # Look for array-like content between [ and ]
                if '[' in content and ']' in content:
                    array_content = content[content.find('['):content.rfind(']')+1]
                    try:
                        return json.loads(array_content)
                    except:
                        return []
                return []
                
        except Exception as e:
            logger.error(f"Error in Ollama classification: {e}")
            return []

    def classify_deal(self, 
                    title: str, 
                    url: str, 
                    category_embeddings: Dict[str, np.ndarray], 
                    all_categories: List[str]) -> Dict:
        """Classify a single deal using both embeddings and Ollama"""
        start_time = time()
        
        # Get embedding for the deal
        deal_text = f"{title} {url}"
        deal_embedding = self.get_embedding(deal_text)
        
        # Get similar categories using embeddings
        similar_cats = self.find_similar_categories(deal_embedding, category_embeddings)
        embedding_categories = [cat for cat, _ in similar_cats]
        
        # Use Ollama for final classification
        ollama_categories = self.classify_with_ollama(title, url, all_categories)
        
        # Combine results
        latency = time() - start_time
        
        return {
            'embedding_categories': embedding_categories,
            'ollama_categories': ollama_categories,
            'final_categories': list(set(embedding_categories + ollama_categories))[:3],
            'latency': latency
        }

    def process_deals(self, deals: pd.DataFrame, sample_size: Optional[int] = None):
        """Process multiple deals"""
        try:
            # Load categories
            categories_df = self.load_categories()
            all_categories = categories_df['name'].tolist()
            
            # Generate category embeddings
            logger.info("Generating category embeddings...")
            category_embeddings = self.generate_category_embeddings(all_categories)
            
            # Sample deals if requested
            if sample_size:
                deals = deals.sample(n=min(sample_size, len(deals)))
            
            results = []
            total_latency = 0
            
            # Process each deal
            for idx, row in track(deals.iterrows(), description="Processing deals"):
                result = self.classify_deal(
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
                    'ollama_categories': result['ollama_categories'],
                    'final_categories': result['final_categories'],
                    'latency': result['latency']
                })
                
                total_latency += result['latency']
            
            # Create results DataFrame
            results_df = pd.DataFrame(results)
            
            # Calculate metrics
            metrics = {
                'total_deals': len(results),
                'total_latency': total_latency,
                'avg_latency_per_deal': total_latency / len(results),
                'embedding_model': "all-MiniLM-L6-v2",  # Using the model name directly
                'llm_model': 'deepseek-r1:1.5b'  # Using deepseek-r1:1.5b as our LLM
            }
            
            return results_df, metrics
            
        except Exception as e:
            logger.error(f"Error processing deals: {e}")
            raise

def save_results(results_df: pd.DataFrame, metrics: Dict, base_path: Path):
    """Save results and metrics to files"""
    # Save predictions
    output_path = base_path / 'free_embedding_predictions.csv'
    results_df.to_csv(output_path, index=False)
    
    # Save metrics
    metrics_path = base_path / 'free_embedding_metrics.json'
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
    table.add_column("Ollama Categories")
    table.add_column("Final Categories")
    
    for _, row in results_df.head().iterrows():
        table.add_row(
            str(row['deal_id']),
            row['title'],
            ', '.join(row['embedding_categories']),
            ', '.join(row['ollama_categories']),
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
            f"{value:.4f}" if isinstance(value, float) and key != 'embedding_model' else str(value)
        )
    
    console.print(metrics_table)

def main():
    try:
        # Initialize classifier
        classifier = FreeEmbeddingClassifier()
        
        # Load deals
        base_path = Path(__file__).parent.parent
        deals_df = pd.read_csv(base_path / 'data' / 'deals.csv')
        
        # Process deals
        logger.info("Processing deals...")
        results_df, metrics = classifier.process_deals(deals_df, sample_size=10)
        
        # Save results
        save_results(results_df, metrics, base_path)
        
        # Display results
        display_results(results_df, metrics)
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise

if __name__ == "__main__":
    main()