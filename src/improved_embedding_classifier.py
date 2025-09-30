import pandas as pd
import numpy as np
from time import time
import os
from pathlib import Path
import json
import logging
import pickle
from typing import List, Dict, Optional, Union
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.table import Table
from rich import print as rprint
from rich.progress import track
import ollama
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ImprovedEmbeddingClassifier:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the improved embedding-based classifier
        
        Args:
            model_name: Name of the sentence-transformers model to use
        """
        self.embedding_model = SentenceTransformer(model_name)
        self.console = Console()
        self.model_name = model_name
        
        # Setup paths
        self.base_path = Path(__file__).parent.parent
        self.embeddings_dir = self.base_path / 'embeddings'
        self.embeddings_dir.mkdir(exist_ok=True)
        
        # Initialize caches
        self.embedding_cache = {}
        self.category_embeddings_cache = {}
        
        # Load existing caches
        self.load_caches()
        
        # Classification prompt template
        self.prompt_template = """You are a product deal classifier. Analyze the deal and categorize it accurately.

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

    def get_cache_paths(self) -> tuple:
        """Get paths for cache files with timestamps"""
        timestamp = datetime.now().strftime("%Y%m%d")
        return (
            self.embeddings_dir / f'deal_embeddings_{timestamp}.pkl',
            self.embeddings_dir / f'category_embeddings_{timestamp}.pkl'
        )

    def load_caches(self):
        """Load existing embedding caches"""
        deal_cache_path, category_cache_path = self.get_cache_paths()
        
        try:
            if deal_cache_path.exists():
                with open(deal_cache_path, 'rb') as f:
                    self.embedding_cache = pickle.load(f)
                logger.info(f"Loaded {len(self.embedding_cache)} cached deal embeddings")
            
            if category_cache_path.exists():
                with open(category_cache_path, 'rb') as f:
                    self.category_embeddings_cache = pickle.load(f)
                logger.info(f"Loaded {len(self.category_embeddings_cache)} cached category embeddings")
        except Exception as e:
            logger.error(f"Error loading caches: {e}")
            self.embedding_cache = {}
            self.category_embeddings_cache = {}

    def save_caches(self):
        """Save embedding caches"""
        deal_cache_path, category_cache_path = self.get_cache_paths()
        
        try:
            with open(deal_cache_path, 'wb') as f:
                pickle.dump(self.embedding_cache, f)
            
            with open(category_cache_path, 'wb') as f:
                pickle.dump(self.category_embeddings_cache, f)
            
            logger.info(f"Saved embeddings to {self.embeddings_dir}")
        except Exception as e:
            logger.error(f"Error saving caches: {e}")

    def get_embedding(self, text: str, cache_key: str = None) -> np.ndarray:
        """Get embedding for text, using cache if available"""
        cache_key = cache_key or text
        
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]
        
        try:
            embedding = self.embedding_model.encode(text, convert_to_numpy=True)
            self.embedding_cache[cache_key] = embedding
            return embedding
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return None

    def load_categories(self) -> pd.DataFrame:
        """Load and prepare category data"""
        categories_df = pd.read_csv(self.base_path / 'data' / 'categories.csv')
        return categories_df

    def generate_category_embeddings(self, categories: List[str]) -> Dict[str, np.ndarray]:
        """Generate embeddings for categories, using cache when possible"""
        category_embeddings = {}
        
        for category in track(categories, description="Generating category embeddings"):
            if category in self.category_embeddings_cache:
                category_embeddings[category] = self.category_embeddings_cache[category]
            else:
                embedding = self.get_embedding(category)
                if embedding is not None:
                    category_embeddings[category] = embedding
                    self.category_embeddings_cache[category] = embedding
        
        return category_embeddings

    def find_similar_categories(self, 
                              text_embedding: np.ndarray, 
                              category_embeddings: Dict[str, np.ndarray], 
                              top_n: int = 3) -> List[tuple]:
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
            
            # Check if model exists, if not pull it
            try:
                ollama.pull('deepseek-r1:1.5b')
            except Exception as e:
                logger.error(f"Failed to pull deepseek-r1:1.5b model: {e}")
                return []
            
            response = ollama.chat(
                model='deepseek-r1:1.5b',
                messages=[
                    {'role': 'system', 'content': 'You are a product categorization expert.'},
                    {'role': 'user', 'content': prompt}
                ]
            )
            
            try:
                categories = json.loads(response['message']['content'])
                return categories
            except json.JSONDecodeError:
                content = response['message']['content']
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
            'latency': latency,
            'embedding': deal_embedding.tolist()  # Store the embedding
        }

    def select_deals(self, deals_df: pd.DataFrame, deal_ids: List[int] = None) -> pd.DataFrame:
        """Select specific deals to process"""
        if deal_ids is None:
            return deals_df
        return deals_df[deals_df['id'].isin(deal_ids)]

    def process_deals(self, deals: pd.DataFrame, deal_ids: List[int] = None, sample_size: Optional[int] = None):
        """Process multiple deals with optional filtering"""
        try:
            # Load categories
            categories_df = self.load_categories()
            all_categories = categories_df['name'].tolist()
            
            # Generate category embeddings
            logger.info("Generating category embeddings...")
            category_embeddings = self.generate_category_embeddings(all_categories)
            
            # Filter deals if deal_ids provided
            deals = self.select_deals(deals, deal_ids)
            
            # Sample deals if requested
            if sample_size and not deal_ids:  # Don't sample if specific deals requested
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
                    'latency': result['latency'],
                    'embedding': result['embedding']
                })
                
                total_latency += result['latency']
            
            # Create results DataFrame
            results_df = pd.DataFrame(results)
            
            # Save embeddings
            self.save_caches()
            
            # Calculate metrics
            metrics = {
                'total_deals': len(results),
                'total_latency': total_latency,
                'avg_latency_per_deal': total_latency / len(results),
                'embedding_model': self.model_name,
                'llm_model': 'deepseek-r1:1.5b'
            }
            
            return results_df, metrics
            
        except Exception as e:
            logger.error(f"Error processing deals: {e}")
            raise

def interactive_deal_selection(deals_df: pd.DataFrame) -> Optional[List[int]]:
    """Allow user to interactively select deals to process"""
    console = Console()
    
    console.print("\n[bold green]Available Deals:[/bold green]")
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Index")
    table.add_column("Deal ID")
    table.add_column("Title")
    
    for idx, row in deals_df.iterrows():
        table.add_row(
            str(idx),
            str(row['id']),
            row['title'][:50] + "..."
        )
    
    console.print(table)
    
    while True:
        selected = input("\nEnter deal indices (comma-separated) or press Enter for all deals: ").strip()
        if not selected:
            return None
        
        try:
            indices = [int(i.strip()) for i in selected.split(',')]
            if all(0 <= i < len(deals_df) for i in indices):
                selected_ids = deals_df.iloc[indices]['id'].tolist()
                return selected_ids
            else:
                print("Invalid indices. Please try again.")
        except ValueError:
            print("Invalid input. Please enter numbers separated by commas.")

def save_results(results_df: pd.DataFrame, metrics: Dict, base_path: Path):
    """Save results and metrics to files"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save predictions (without embeddings for CSV readability)
    results_for_csv = results_df.drop('embedding', axis=1)
    output_path = base_path / f'predictions_{timestamp}.csv'
    results_for_csv.to_csv(output_path, index=False)
    
    # Save full results including embeddings
    full_output_path = base_path / 'embeddings' / f'full_results_{timestamp}.pkl'
    with open(full_output_path, 'wb') as f:
        pickle.dump(results_df, f)
    
    # Save metrics
    metrics_path = base_path / 'embeddings' / f'metrics_{timestamp}.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Results saved to {output_path}")
    logger.info(f"Full results with embeddings saved to {full_output_path}")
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
        classifier = ImprovedEmbeddingClassifier()
        
        # Load deals
        base_path = Path(__file__).parent.parent
        deals_df = pd.read_csv(base_path / 'data' / 'deals.csv')
        
        # Interactive deal selection
        selected_ids = interactive_deal_selection(deals_df)
        
        # Process deals
        logger.info("Processing deals...")
        results_df, metrics = classifier.process_deals(deals_df, deal_ids=selected_ids, sample_size=10)
        
        # Save results
        save_results(results_df, metrics, base_path)
        
        # Display results
        display_results(results_df, metrics)
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise

if __name__ == "__main__":
    main()