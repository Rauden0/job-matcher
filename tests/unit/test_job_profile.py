from jobmatcher.domain import JobFacts
from jobmatcher.ingest.job_profile import embed_profile
from jobmatcher.search.embeddings import HashingEmbedder

FACTS = JobFacts(seniority="senior", remote_policy="hybrid", required_skills=["python"])


async def test_profile_chunk_is_built_from_the_new_facts_and_embedded() -> None:
    embedder = HashingEmbedder(8)
    profile = await embed_profile(embedder, "Python Dev", "acme", FACTS)

    assert profile.content == "Python Dev — acme\nsenior, hybrid\npython"
    assert profile.embedding == (await embedder.embed_documents([profile.content]))[0]
    assert (profile.company, profile.embedding_model) == ("acme", "hashing-8")


async def test_facts_without_profile_traits_have_no_chunk() -> None:
    profile = await embed_profile(HashingEmbedder(8), "Dev", "acme", JobFacts())
    assert (profile.content, profile.embedding) == (None, None)
