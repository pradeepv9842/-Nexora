import os
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import numpy as np
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

try:
    # Load model
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    raise SystemExit("Exiting program due to model initialization failure.")

# Dataset
products = [
    {"id": 1, "name": "Boho Dress", "desc": "Flowy linen dress with earthy tones, perfect for festivals and laid-back summer vibes.", "tags": ["boho", "festival", "flowy"]},
    {"id": 2, "name": "Urban Moto Jacket", "desc": "Leather-look moto jacket with sharp lines and metallic zips — energetic urban chic.", "tags": ["urban", "edgy", "chic"]},
    {"id": 3, "name": "Cozy Knit Sweater", "desc": "Oversized knit sweater in neutral colors, warm and cozy for slow weekends.", "tags": ["cozy", "casual", "minimal"]},
    {"id": 4, "name": "Sport Luxe Sneakers", "desc": "Lightweight sneakers blending performance and streetwear style for active city life.", "tags": ["sporty", "urban", "active"]},
    {"id": 5, "name": "Minimalist Trench", "desc": "Clean-lined trench coat in stone gray — refined minimal elegance.", "tags": ["minimal", "refined", "workwear"]},
    {"id": 6, "name": "Retro Floral Blouse", "desc": "Vintage-inspired blouse with retro florals and soft ruffles — romantic daytime energy.", "tags": ["retro", "romantic", "daytime"]},
]

try:
    data_frame = pd.DataFrame(products)
    # Generate embeddings for each product
    data_frame["embedding"] = data_frame["desc"].apply(lambda x: model.encode(x))
    print("Embeddings generated successfully!")
except Exception as e:
    print(f"Error generating embeddings: {e}")
    raise

# Function for recommendations
def recommend_products(user_input, data_frame, top_n=3):
    try:
        if not user_input.strip():
            raise ValueError("User input cannot be empty.")
        
        # Encode user query
        user_embedding = model.encode(user_input, convert_to_numpy=True)
        
        # Compute cosine similarity
        product_embeddings = np.vstack(data_frame["embedding"].values)
        similarities = cosine_similarity([user_embedding], product_embeddings)[0]
        data_frame['similarity'] = similarities

        # Get top N results
        recommended = data_frame.sort_values(by='similarity', ascending=False).head(top_n)
        return recommended[['id', 'name', 'desc', 'similarity']]
    
    except Exception as e:
        print(f"Error in recommendation process: {e}")
        return pd.DataFrame(columns=['id', 'name', 'desc', 'similarity'])

# Run the program
if __name__ == "__main__":
    try:
        user_input = "Looking for a stylish and comfortable outfit for a casual day out in the city."
        print(f"Searching for matches to: '{user_input}'")

        recommendations = recommend_products(user_input, data_frame)

        if not recommendations.empty:
            print("\nTop Product Recommendations:")
            print(recommendations.to_string(index=False))
        else:
            print("\nNo recommendations found. Try a different vibe description.")
    except Exception as e:
        print(f"Unexpected error: {e}")
