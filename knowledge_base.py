from typing import Any, Dict

import chromadb
import numpy as np
from chromadb import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
from sklearn.feature_extraction.text import HashingVectorizer

# Store ChromaDB data locally in a folder inside the project
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "pizza_knowledge"

# Payment methods are intentionally not configured yet (None = unavailable)
PAYMENT_METHODS: list[str] | None = None

# Single source of truth for sample pizza pricing
PIZZA_MENU = {
    "margherita": {"name": "Classic Margherita Pizza", "base_price": 12},
    "veggie": {"name": "Garden Veggie Pizza", "base_price": 13},
    "pepperoni": {"name": "Pepperoni Feast Pizza", "base_price": 14},
    "bbq chicken": {"name": "BBQ Chicken Pizza", "base_price": 15},
}

SIZE_UPCHARGES = {
    "small": {"label": "Small 10-inch", "upcharge": 0},
    "medium": {"label": "Medium 12-inch", "upcharge": 3},
    "large": {"label": "Large 16-inch", "upcharge": 6},
}


@register_embedding_function
class LocalTextEmbeddingFunction(EmbeddingFunction[Documents]):
    """Simple, offline text embedding function using scikit-learn (no API keys or downloads)."""

    def __init__(self, n_features: int = 2048):
        self.n_features = n_features
        self.word_vectorizer = HashingVectorizer(
            n_features=n_features // 2,
            analyzer="word",
            ngram_range=(1, 2),
            stop_words="english",
            alternate_sign=False,
        )
        self.char_vectorizer = HashingVectorizer(
            n_features=n_features // 2,
            analyzer="char_wb",
            ngram_range=(3, 4),
            alternate_sign=False,
        )

    def __call__(self, input: Documents) -> Embeddings:
        word_vecs = self.word_vectorizer.transform(input).toarray()
        char_vecs = self.char_vectorizer.transform(input).toarray()
        combined = np.hstack([word_vecs, char_vecs]).astype(np.float32)

        # Normalize each vector to unit length so distance reflects similarity
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = combined / norms
        return normalized.tolist()

    @staticmethod
    def name() -> str:
        return "local_text_hashing"

    def get_config(self) -> Dict[str, Any]:
        return {"n_features": self.n_features}

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "LocalTextEmbeddingFunction":
        return LocalTextEmbeddingFunction(n_features=config.get("n_features", 2048))


# Sample pizza shop knowledge base (menu, prices, hours, delivery, dietary info)
SAMPLE_PIZZA_DATA = [
    {
        "id": "menu_flavors",
        "text": "Available pizza flavors and base prices (Small 10-inch): Classic Margherita ($12), Garden Veggie ($13), Pepperoni Feast ($14), and BBQ Chicken ($15).",
    },
    {
        "id": "menu_margherita",
        "text": "Classic Margherita Pizza ($12): San Marzano tomato sauce, fresh mozzarella cheese, fresh basil leaves, and extra-virgin olive oil on a hand-tossed crust.",
    },
    {
        "id": "menu_pepperoni",
        "text": "Pepperoni Feast Pizza ($14): Classic tomato sauce, mozzarella cheese, and crispy cupped pepperoni slices.",
    },
    {
        "id": "menu_veggie",
        "text": "Garden Veggie Pizza ($13): Tomato sauce, mozzarella, roasted bell peppers, red onions, mushrooms, black olives, and baby spinach.",
    },
    {
        "id": "menu_bbq_chicken",
        "text": "BBQ Chicken Pizza ($15): Smoky barbecue sauce, grilled chicken breast, red onions, cilantro, and smoked gouda with mozzarella.",
    },
    {
        "id": "sizes_and_crusts",
        "text": "Pizza sizes, crusts, and large pizza price: Small 10-inch (base price $12-$15), Medium 12-inch (+$3, $15-$18), Large 16-inch (+$6, $18-$21 depending on flavor). Crust options include Classic Hand-Tossed, Thin & Crispy, and Gluten-Free (+$2, available in Small and Medium).",
    },
    {
        "id": "hours_and_location",
        "text": "Opening hours, shop address, and location: Tony's Slice House is open Monday to Thursday 11:00 AM - 10:00 PM, Friday and Saturday 11:00 AM - 11:30 PM, and Sunday 12:00 PM - 9:00 PM. Shop address: Located at 123 Main Street.",
    },
    {
        "id": "delivery_info",
        "text": "Delivery and pickup policy: Free delivery on orders over $25 within a 5-mile radius (otherwise $3.99 delivery fee). Average delivery time is 30-40 minutes. Pickup orders are usually ready in 15-20 minutes.",
    },
    {
        "id": "dietary_and_allergens",
        "text": "Dietary and allergen options: We offer vegan mozzarella cheese (+$2) on any pizza and a gluten-free crust (+$2). Note that our kitchen handles wheat flour, dairy, and nuts, so cross-contact is possible.",
    },
    {
        "id": "special_deals",
        "text": "Special and family deals: Family Deal includes 2 Large 16-inch classic pizzas and a 2-liter soda for $34. Tuesday Two-for-One on any Medium Classic Margherita or Pepperoni Feast. Lunch Special (Mon-Fri 11 AM - 2 PM): Personal 10-inch 1-topping pizza plus a canned soda for $10.",
    },
]


def get_collection():
    """Create or open the local ChromaDB collection and keep sample data synced."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    embedding_fn = LocalTextEmbeddingFunction()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[item["id"] for item in SAMPLE_PIZZA_DATA],
        documents=[item["text"] for item in SAMPLE_PIZZA_DATA],
    )

    return collection


def _expand_query(query: str) -> str:
    """Expand common Roman Urdu price, flavor, and address terms for English search."""
    replacements = {
        "kitne": "price cost",
        "kitna": "price cost",
        "qeemat": "price",
        "konse": "available flavors",
        "konsi": "available flavors",
        "address": "shop address location",
        "kahan": "shop address location located",
        "located": "shop address location",
        "pata": "shop address location",
        "jagah": "shop address location",
        "shop": "shop address location",
    }
    words = query.lower().split()
    extra = [replacements[w] for w in words if w in replacements]
    return f"{query} {' '.join(extra)}".strip()


def search_knowledge(query: str, n_results: int = 2) -> list[dict]:
    """Search ChromaDB for pizza business facts matching the user's question."""
    collection = get_collection()
    results = collection.query(
        query_texts=[_expand_query(query)],
        n_results=n_results,
    )

    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]

    matches = []
    for doc, distance in zip(documents, distances):
        matches.append({"text": doc, "distance": distance})

    return matches
