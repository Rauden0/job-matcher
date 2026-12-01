from functools import lru_cache

from jobmatcher.config import get_settings
from jobmatcher.db.session import get_sessionmaker
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.extraction import Extractor, LLMExtractor
from jobmatcher.ingest.indexer import Indexer
from jobmatcher.llm import get_llm
from jobmatcher.search.embeddings import get_embedder


def build_extractor() -> Extractor:
    llm = get_llm()
    return LLMExtractor(llm) if llm else HeuristicExtractor()


@lru_cache
def get_indexer() -> Indexer:
    return Indexer(
        get_sessionmaker(),
        build_extractor(),
        get_embedder(),
        defer_extraction=get_settings().extraction_mode == "batch",
    )
