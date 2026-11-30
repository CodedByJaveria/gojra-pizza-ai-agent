from typing import Any, Dict
from pathlib import Path

import chromadb
import numpy as np
from chromadb import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
from sklearn.feature_extraction.text import HashingVectorizer

# Store ChromaDB data locally in a folder inside the project
CHROMA_PATH = str(Path(__file__).resolve().parent / "chroma_db")
COLLECTION_NAME = "pizza_knowledge"

# Payment, address, hours, and delivery zones are unknown; the assistant must not invent them.
PAYMENT_METHODS: list[str] | None = None
MENU_IS_SAMPLE = True
CURRENCY = "PKR"
SHOP_INFO = {
    "address": None,
    "opening_hours": None,
    "delivery_areas": [],
    "delivery_fee_pkr": None,
    "deals": [],
}

# Demo-only prices. Replace these with verified Gojra Pizza prices before taking real orders.
PIZZA_MENU = {
    "margherita": {"name": "Classic Margherita Pizza", "base_price": 650},
    "veggie": {"name": "Garden Veggie Pizza", "base_price": 750},
    "pepperoni": {"name": "Pepperoni Feast Pizza", "base_price": 900},
    "bbq chicken": {"name": "BBQ Chicken Pizza", "base_price": 950},
}

SIZE_UPCHARGES = {
    "small": {"label": "Small 8-inch", "upcharge": 0},
    "medium": {"label": "Medium 10-inch", "upcharge": 300},
    "large": {"label": "Large 12-inch", "upcharge": 600},
}

# Optional cart choices for a demo only; confirm actual Gojra Pizza stock/prices.
CRUST_OPTIONS = {
    "classic": {"label": "Classic crust", "upcharge": 0},
    "thin": {"label": "Thin crust", "upcharge": 0},
    "stuffed": {"label": "Stuffed crust", "upcharge": 250},
}
DRINK_MENU = {
    "cola": {"name": "Cola 500 ml", "price": 120},
    "water": {"name": "Water 500 ml", "price": 70},
}
DEAL_MENU = {
    "family_bundle": {
        "name": "Demo Family Bundle (2 medium pizzas + 1 cola)",
        "price": 1600,
    },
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


# Sample knowledge. Unknown shop facts are explicitly marked unconfigured instead of fabricated.
SAMPLE_PIZZA_DATA = [
    {
        "id": "menu_flavors",
        "text": "DEMO MENU ONLY; prices are examples and must be verified by Gojra Pizza. Sample pizza flavors and small-size prices in PKR: Classic Margherita (Rs 650), Garden Veggie (Rs 750), Pepperoni Feast (Rs 900), BBQ Chicken (Rs 950).",
    },
    {
        "id": "menu_margherita",
        "text": "Demo menu item: Classic Margherita Pizza. Its final ingredients and availability must be confirmed by Gojra Pizza.",
    },
    {
        "id": "menu_pepperoni",
        "text": "Demo menu item: Pepperoni Feast Pizza. Its final ingredients and availability must be confirmed by Gojra Pizza.",
    },
    {
        "id": "menu_veggie",
        "text": "Demo menu item: Garden Veggie Pizza. Its final ingredients and availability must be confirmed by Gojra Pizza.",
    },
    {
        "id": "menu_bbq_chicken",
        "text": "Demo menu item: BBQ Chicken Pizza. Its final ingredients and availability must be confirmed by Gojra Pizza.",
    },
    {
        "id": "sizes_and_crusts",
        "text": "DEMO SIZES AND CRUSTS ONLY: Small 8-inch, Medium 10-inch, and Large 12-inch. Demo size additions are Rs 0, Rs 300, and Rs 600. Sample crusts are Classic, Thin, and Stuffed (demo +Rs 250). Actual sizes, crust options, and prices are not confirmed by Gojra Pizza.",
    },
    {
        "id": "drinks_and_deals",
        "text": "DEMO EXTRAS ONLY: Cola 500 ml Rs 120; Water 500 ml Rs 70; Demo Family Bundle is 2 medium pizzas plus 1 cola for Rs 1600. These examples are not verified Gojra Pizza offers; confirm all stock and prices with the shop.",
    },
    {
        "id": "hours_and_location",
        "text": "Gojra Pizza's street address and opening hours have not been configured. Do not guess them; ask the shop for current details.",
    },
    {
        "id": "delivery_info",
        "text": "Gojra Pizza's delivery areas, delivery fee, and delivery time have not been configured. Do not promise delivery until the shop confirms the customer's address.",
    },
    {
        "id": "dietary_and_allergens",
        "text": "Gojra Pizza's dietary and allergen information has not been configured. Ask the shop before promising that an item is safe for an allergy.",
    },
    {
        "id": "special_deals",
        "text": "DEMO DEAL ONLY: Family Bundle includes 2 medium pizzas and 1 cola for Rs 1600. This is a made-up sample offer for the prototype and is not a real or verified Gojra Pizza deal. Ask the shop for current offers.",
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
