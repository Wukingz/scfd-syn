"""Tests for candidate selector logic."""

import pytest

from scfd_syn.ast.schemas import (
    FunctionContext,
    LineStructureRecord,
    NodeInfo,
    Span,
)
from scfd_syn.candidate.scorer import ScoringConfig
from scfd_syn.candidate.selector import (
    _build_eligible_list,
    _get_context_lines,
    _make_candidate_id,
    _pick_primary_subtype,
    _release_to_project,
)
from scfd_syn.candidate.weights import WeightTable
from scfd_syn.catalog.matcher import match_line
from scfd_syn.catalog.schema import LineMatchResult, SubtypeMatch, TargetCatalog
from scfd_syn.schemas.candidate import EligibleSubtype


class TestHelpers:
    def test_release_to_project(self):
        assert _release_to_project("activemq-5.0.0") == "activemq"
        assert _release_to_project("camel-1.4.0") == "camel"
        assert _release_to_project("noversion") == "noversion"

    def test_make_candidate_id(self):
        cid = _make_candidate_id("rel-1.0", "Foo.java", 42)
        assert cid == "rel-1.0::Foo.java::42"


class TestPickPrimarySubtype:
    def test_single_eligible(self):
        eligible = [EligibleSubtype(family_id="A", family_name="call", subtype_id="A1", subtype_name="call_statement")]
        wt = WeightTable({"A": 1.0}, {"A1": 1.0})
        fam, sub = _pick_primary_subtype(eligible, wt)
        assert fam == "A"
        assert sub == "A1"

    def test_picks_highest_weight(self):
        eligible = [
            EligibleSubtype(family_id="A", family_name="call", subtype_id="A1", subtype_name="s1"),
            EligibleSubtype(family_id="B", family_name="state", subtype_id="B3", subtype_name="s2"),
        ]
        wt = WeightTable({"A": 1.0, "B": 2.0}, {"A1": 1.0, "B3": 3.0})
        fam, sub = _pick_primary_subtype(eligible, wt)
        assert fam == "B"
        assert sub == "B3"

    def test_empty_eligible(self):
        wt = WeightTable()
        fam, sub = _pick_primary_subtype([], wt)
        assert fam == ""
        assert sub == ""


class TestBuildEligibleList:
    def test_filters_matched_only(self):
        result = LineMatchResult(
            file_path="F.java", release="r", original_line_number=1,
            matches=[
                SubtypeMatch(family_id="A", family_name="call", subtype_id="A1",
                             subtype_name="s1", matched=True, match_reasons=["reason1"]),
                SubtypeMatch(family_id="B", family_name="state", subtype_id="B1",
                             subtype_name="s2", matched=False, reject_reasons=["rejected"]),
            ],
        )
        eligible = _build_eligible_list(result)
        assert len(eligible) == 1
        assert eligible[0].subtype_id == "A1"
        assert eligible[0].match_reasons == ["reason1"]


class TestGetContextLines:
    def _make_structures(self, n: int) -> list[LineStructureRecord]:
        return [
            LineStructureRecord(
                file_path="F.java", release="r",
                original_line_number=i,
                source_text=f"line_{i}",
            )
            for i in range(1, n + 1)
        ]

    def test_middle_line(self):
        structs = self._make_structures(10)
        before, after = _get_context_lines(structs, 5, 2, 2)
        assert before == ["line_3", "line_4"]
        assert after == ["line_6", "line_7"]

    def test_first_line_no_before(self):
        structs = self._make_structures(5)
        before, after = _get_context_lines(structs, 1, 3, 2)
        assert before == ["", "", ""]
        assert after == ["line_2", "line_3"]

    def test_last_line_no_after(self):
        structs = self._make_structures(5)
        before, after = _get_context_lines(structs, 5, 2, 3)
        assert before == ["line_3", "line_4"]
        assert after == ["", "", ""]


class TestSelectorWithCatalog:
    """Integration test using catalog matcher to verify selector builds eligible lists correctly."""

    @pytest.fixture
    def catalog(self):
        from scfd_syn.catalog.loader import load_catalog
        from pathlib import Path
        return load_catalog(Path("configs/target_types/catalog.yaml"))

    def test_return_statement_matches_a2_and_b3(self, catalog):
        rec = LineStructureRecord(
            file_path="Test.java", release="test-1.0",
            original_line_number=1,
            statement_kind="return_statement",
            covering_node=NodeInfo(
                node_type="method_invocation",
                span=Span(start_line=1, end_line=1, start_col=0, end_col=10),
            ),
        )
        result = match_line(rec, catalog)
        eligible = _build_eligible_list(result)
        ids = {e.subtype_id for e in eligible}
        assert "A2" in ids
        assert "B3" in ids
        assert len(eligible) >= 2
