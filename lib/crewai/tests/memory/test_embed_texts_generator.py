from crewai.memory.types import embed_texts


def test_embed_texts_accepts_generator_embedder() -> None:
    def embedder(texts: list[str]):
        yield from ([float(len(text))] for text in texts)

    assert embed_texts(embedder, ["a", "bb"]) == [[1.0], [2.0]]
