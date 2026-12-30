"""RAG retrieval, lexicon management, and sliding-window pun detection engine."""

from .engine import (
    DEFAULT_LEXICON,
    DEFAULT_LEXICON_PATH,
    build_phonetic_index,
    build_rag_detect_prompt,
    build_rag_generate_prompt,
    detect_puns,
    export_lexicon,
    get_default_lexicon,
    load_lexicon_from_dataset,
    retrieve_similar_words,
)

__all__ = [
    "DEFAULT_LEXICON",
    "DEFAULT_LEXICON_PATH",
    "build_phonetic_index",
    "build_rag_detect_prompt",
    "build_rag_generate_prompt",
    "detect_puns",
    "export_lexicon",
    "get_default_lexicon",
    "load_lexicon_from_dataset",
    "retrieve_similar_words",
]
