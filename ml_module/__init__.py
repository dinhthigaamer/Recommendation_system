"""ml_module: Machine Learning & Hybrid Filtering package for Recommendation_system."""

from .base import BaseRecommender
from .classic_models import ContentBasedModel, SparseItemCF, SparseUserCF
from .data_loader import build_tfidf_matrix, load_and_split_data, load_books_metadata
from .hybrid_models import (
    CascadeHybridRecommender,
    StackingHybridRecommender,
    SwitchingHybridRecommender,
    WeightedHybridRecommender,
)
from .ml_models import BiasedMFModel, NCFRecommender, XGBoostRecommender

__all__ = [
    "BaseRecommender",
    "load_books_metadata",
    "load_and_split_data",
    "build_tfidf_matrix",
    "SparseUserCF",
    "SparseItemCF",
    "ContentBasedModel",
    "BiasedMFModel",
    "XGBoostRecommender",
    "NCFRecommender",
    "WeightedHybridRecommender",
    "SwitchingHybridRecommender",
    "CascadeHybridRecommender",
    "StackingHybridRecommender",
]
