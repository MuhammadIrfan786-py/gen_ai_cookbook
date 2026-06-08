import chromadb
from chromadb.config import Settings
import pickle
import json
from tqdm import tqdm

class RecipeVectorDB:
    """
    Manages recipe embeddings in ChromaDB for semantic search
    """
    
    def __init__(self, persist_directory="./chroma_db"):
        """
        Initialize ChromaDB client
        
        Args:
            persist_directory: Directory to persist the database
        """
        print("Initializing ChromaDB...")
        
        # Create persistent client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name="recipe_collection",
            metadata={"description": "Cookbook AI Recipe Collection"}
        )
        
        print(f"✓ ChromaDB initialized at: {persist_directory}")
        print(f"✓ Collection: {self.collection.name}")
        print(f"✓ Current document count: {self.collection.count()}")
    
    def load_embeddings(self, filepath='recipe_embeddings.pkl'):
        """
        Load recipe embeddings from pickle file
        """
        with open(filepath, 'rb') as f:
            chunks_with_embeddings = pickle.load(f)
        print(f"Loaded {len(chunks_with_embeddings)} recipes with embeddings")
        return chunks_with_embeddings
    
    def add_recipes_to_db(self, chunks_with_embeddings, batch_size=100):
        """
        Add recipe embeddings to ChromaDB
        
        Args:
            chunks_with_embeddings: List of chunks with embeddings
            batch_size: Number of documents to add at once
        """
        total_recipes = len(chunks_with_embeddings)
        print(f"\nAdding {total_recipes} recipes to vector database...")
        
        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        for i, chunk in enumerate(tqdm(chunks_with_embeddings, desc="Processing recipes")):
            # Generate unique ID
            recipe_id = f"recipe_{chunk['metadata']['recipe_id']}_{i}"
            ids.append(recipe_id)
            
            # Add embedding
            embeddings.append(chunk['embedding'])
            
            # Add document text
            documents.append(chunk['text'])
            
            # Add metadata (ChromaDB requires simple types)
            metadata = {
                'recipe_id': str(chunk['metadata']['recipe_id']),
                'recipe_name': chunk['metadata']['recipe_name'],
                'n_steps': chunk['metadata'].get('n_steps', 0),
                'n_ingredients': chunk['metadata'].get('n_ingredients', 0),
                'minutes': chunk['metadata'].get('minutes', 0),
            }
            
            # Add nutritional info if available
            for key in ['calories', 'protein', 'carbohydrates', 'fat']:
                if key in chunk['metadata']:
                    metadata[key] = float(chunk['metadata'][key])
            
            # Add tags as string (ChromaDB doesn't support lists in metadata)
            if 'tags' in chunk['metadata']:
                tags = chunk['metadata']['tags']
                if isinstance(tags, list):
                    metadata['tags'] = ', '.join(tags)
                else:
                    metadata['tags'] = str(tags)
            
            metadatas.append(metadata)
        
        # Add to collection in batches
        print("\nInserting into ChromaDB...")
        for i in tqdm(range(0, len(ids), batch_size), desc="Batch upload"):
            end_idx = min(i + batch_size, len(ids))
            
            self.collection.add(
                ids=ids[i:end_idx],
                embeddings=embeddings[i:end_idx],
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx]
            )
        
        print(f"\n✓ Successfully added {total_recipes} recipes to database")
        print(f"✓ Total documents in collection: {self.collection.count()}")
    
    def search_recipes(self, query, n_results=5, filters=None):
        """
        Search for recipes using natural language query
        
        Args:
            query: Natural language search query
            n_results: Number of results to return
            filters: Optional metadata filters (e.g., {"minutes": {"$lt": 30}})
        
        Returns:
            Search results with recipes and metadata
        """
        print(f"\nSearching for: '{query}'")
        
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=filters
        )
        
        return results
    
    def display_search_results(self, results):
        """
        Display search results in a readable format
        """
        print("\n" + "="*80)
        print("SEARCH RESULTS")
        print("="*80)
        
        if not results['documents'][0]:
            print("No results found.")
            return
        
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ), 1):
            print(f"\n{i}. {metadata['recipe_name']}")
            print(f"   Relevance Score: {1 - distance:.4f}")
            print(f"   Time: {metadata.get('minutes', 'N/A')} minutes")
            print(f"   Ingredients: {metadata.get('n_ingredients', 'N/A')}")
            print(f"   Steps: {metadata.get('n_steps', 'N/A')}")
            
            if 'calories' in metadata:
                print(f"   Calories: {metadata['calories']:.0f}")
            
            # Show first 200 characters of recipe
            print(f"   Preview: {doc[:200]}...")
            print("-" * 80)
    
    def search_with_filters(self, query, max_time=None, max_calories=None, n_results=5):
        """
        Search with nutritional and time filters
        
        Args:
            query: Search query
            max_time: Maximum cooking time in minutes
            max_calories: Maximum calories per serving
            n_results: Number of results
        """
        filters = {}
        
        if max_time:
            filters['minutes'] = {"$lte": max_time}
        
        if max_calories:
            filters['calories'] = {"$lte": max_calories}
        
        if filters:
            print(f"Filters applied: {filters}")
        
        return self.search_recipes(query, n_results=n_results, filters=filters if filters else None)
    
    def get_stats(self):
        """
        Get database statistics
        """
        count = self.collection.count()
        print(f"\n{'='*50}")
        print("DATABASE STATISTICS")
        print('='*50)
        print(f"Total recipes: {count}")
        print(f"Collection name: {self.collection.name}")
        print('='*50)


# Example usage
if __name__ == "__main__":
    # Initialize vector database
    vector_db = RecipeVectorDB(persist_directory="./chroma_db")
    
    # Load embeddings
    chunks_with_embeddings = vector_db.load_embeddings('recipe_embeddings.pkl')
    
    # Add recipes to database (comment out if already added)
    #vector_db.add_recipes_to_db(chunks_with_embeddings, batch_size=100)
    
    # Get database stats
    vector_db.get_stats()
    
    # Test searches
    print("\n" + "="*80)
    print("TESTING SEMANTIC SEARCH")
    print("="*80)
    
    # Test 1: Basic search
    results = vector_db.search_recipes("quick pasta dinner", n_results=3)
    vector_db.display_search_results(results)
    
    # Test 2: Search with time filter
    print("\n\nSEARCH WITH FILTERS (under 30 minutes):")
    results = vector_db.search_with_filters(
        query="healthy chicken recipe",
        max_time=30,
        n_results=3
    )
    vector_db.display_search_results(results)
    
    # Test 3: Search with calorie filter
    print("\n\nSEARCH WITH FILTERS (under 500 calories):")
    results = vector_db.search_with_filters(
        query="vegetarian dinner",
        max_calories=500,
        n_results=3
    )
    vector_db.display_search_results(results)
    
    print("\n✓ Vector database setup complete!")