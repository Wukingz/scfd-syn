"""Tests for generation example pool bucketing and retrieval."""

from scfd_syn.generation.example_pool import ExamplePool, GenerationExample


def _example(family: str, subtype: str, score: float) -> GenerationExample:
    return GenerationExample(
        family_id=family,
        subtype_id=subtype,
        original_function="void f() { x = y; }",
        edited_function="void f() { x = z; }",
        changed_lines=["x = z;"],
        validation_summary="accepted",
        usefulness_score=score,
    )


class TestExamplePool:
    def test_buckets_by_family_and_subtype(self):
        pool = ExamplePool([_example("A", "A1", 0.5), _example("A", "A2", 0.9)])

        assert pool.family_count("A") == 2
        assert pool.subtype_count("A", "A1") == 1

    def test_retrieve_exact_then_family_fallback_sorted(self):
        pool = ExamplePool([
            _example("A", "A1", 0.4),
            _example("A", "A2", 0.9),
            _example("A", "A1", 0.8),
        ])

        examples = pool.retrieve("A", "A1", k=3)

        assert [ex.usefulness_score for ex in examples] == [0.8, 0.4, 0.9]
        assert examples[0].subtype_id == "A1"

    def test_retrieve_zero(self):
        pool = ExamplePool([_example("A", "A1", 1.0)])

        assert pool.retrieve("A", "A1", k=0) == []
