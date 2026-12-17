"""
Testes para extração de triples.
Executar: pytest tests/test_triples.py -v
"""
from src.extraction.triple_extractor import (
    VALID_NODE_TYPES,
    VALID_RELATION_TYPES,
    normalize_entity,
    parse_llm_response,
)


class TestNormalization:

    def test_removes_articles(self):
        assert normalize_entity("The strict scrutiny") == "strict scrutiny"
        assert normalize_entity("A reasonable expectation") == "reasonable expectation"

    def test_normalizes_ordinals(self):
        assert normalize_entity("14th Amendment") == "fourteenth amendment"
        assert normalize_entity("4th Amendment") == "fourth amendment"

    def test_lowercases(self):
        assert normalize_entity("Due Process") == "due process"
        assert normalize_entity("EQUAL PROTECTION") == "equal protection"

    def test_preserves_case_names(self):
        result = normalize_entity("Brown v. Board of Education")
        assert "brown" in result
        assert "board" in result

    def test_keeps_short_doctrine_names(self):
        # "exclusionary rule" tem só 1 palavra na base — deve ser preservado
        assert normalize_entity("exclusionary rule") == "exclusionary rule"


class TestParsing:

    def test_parses_valid_json(self):
        response = """[
            {
                "subject": "strict scrutiny",
                "subject_type": "StandardOfReview",
                "relation": "HAS_ELEMENT",
                "object": "compelling government interest",
                "object_type": "LegalElement",
                "evidence": "requires a compelling interest"
            }
        ]"""
        triples = parse_llm_response(response, "chunk_1", "doc.pdf")
        assert len(triples) == 1
        assert triples[0].relation == "HAS_ELEMENT"
        assert triples[0].source_chunk_id == "chunk_1"

    def test_handles_markdown_fences(self):
        response = (
            '```json\n[{"subject": "due process", "subject_type": "LegalPrinciple",'
            ' "relation": "DEFINES", "object": "fairness",'
            ' "object_type": "LegalConcept", "evidence": "test"}]\n```'
        )
        triples = parse_llm_response(response, "c1", "d.pdf")
        assert len(triples) == 1

    def test_skips_invalid_relations(self):
        response = (
            '[{"subject": "X", "subject_type": "Case", "relation": "INVALID_REL",'
            ' "object": "Y", "object_type": "Case", "evidence": ""}]'
        )
        triples = parse_llm_response(response, "c1", "d.pdf")
        assert len(triples) == 0

    def test_handles_empty_response(self):
        assert parse_llm_response("[]", "c1", "d.pdf") == []
        assert parse_llm_response("no json here", "c1", "d.pdf") == []

    def test_falls_back_entity_type(self):
        response = (
            '[{"subject": "X", "subject_type": "UnknownType",'
            ' "relation": "DEFINES", "object": "Y", "object_type": "Case",'
            ' "evidence": ""}]'
        )
        triples = parse_llm_response(response, "c1", "d.pdf")
        assert len(triples) == 1
        assert triples[0].subject_type == "LegalConcept"

    def test_skips_empty_entities(self):
        response = (
            '[{"subject": "", "subject_type": "Case", "relation": "CITES",'
            ' "object": "Y", "object_type": "Case", "evidence": ""}]'
        )
        assert parse_llm_response(response, "c1", "d.pdf") == []


class TestOntology:

    def test_new_ontology_types_exist(self):
        assert "StandardOfReview" in VALID_NODE_TYPES
        assert "SuspectClassification" in VALID_NODE_TYPES
        assert "RatioDecidendi" in VALID_NODE_TYPES

    def test_new_relations_exist(self):
        assert "TRIGGERS_STANDARD" in VALID_RELATION_TYPES
        assert "ESTABLISHES_STANDARD" in VALID_RELATION_TYPES
        # SATISFIES_STANDARD foi dividido em SURVIVES_/FAILS_STANDARD (v3)
        assert "SATISFIES_STANDARD" not in VALID_RELATION_TYPES
        assert "SURVIVES_STANDARD" in VALID_RELATION_TYPES
        assert "FAILS_STANDARD" in VALID_RELATION_TYPES
        assert "HAS_RATIO" in VALID_RELATION_TYPES
        assert "RELYING_ON" in VALID_RELATION_TYPES
        assert "ABROGATED_BY" in VALID_RELATION_TYPES
        assert "CONFLICTS_WITH" in VALID_RELATION_TYPES
        assert "INTERPRETS" in VALID_RELATION_TYPES

    def test_counts_match_plan(self):
        # 14 node types (11 jurídicos + Court + DocChunk + RatioDecidendi)
        # 23 relation types (4 normativas + 8 doutrinárias + 11 argumentativas)
        assert len(VALID_NODE_TYPES) == 14
        assert len(VALID_RELATION_TYPES) == 23

    def test_court_type(self):
        assert "Court" in VALID_NODE_TYPES

    def test_decided_by_relation(self):
        assert "DECIDED_BY" in VALID_RELATION_TYPES
