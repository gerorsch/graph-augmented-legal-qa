"""
Testes do entity_preextractor — Fase 1 do pipeline híbrido.
Executar: pytest tests/test_preextractor.py -v
"""
from src.extraction.entity_preextractor import (
    _normalize_case_name,
    format_entities_for_prompt,
    preextract_entities,
)


class TestCaseNormalization:

    def test_strips_eu_case_prefix(self):
        assert _normalize_case_name("Case C-148/02 Garcia Avello") == "garcia avello"
        assert _normalize_case_name("Case 7/56 Algera") == "algera"

    def test_strips_ecr_suffix(self):
        assert _normalize_case_name("Garcia Avello [2003] ECR I-11613") == "garcia avello"

    def test_strips_et_al(self):
        assert _normalize_case_name("Algera et al v Common Assembly") == "algera v common assembly"

    def test_strips_paragraph_ref(self):
        assert _normalize_case_name("K.B., para 33") == "k.b."

    def test_lowercase(self):
        assert _normalize_case_name("Miranda v. Arizona") == "miranda v. arizona"

    def test_handles_multiple_cleaning(self):
        raw = "Case C-148/02 Garcia Avello [2003] ECR I-11613, para 27"
        assert _normalize_case_name(raw) == "garcia avello"


class TestCasesExtraction:

    def test_us_case_citation(self):
        text = "In Miranda v. Arizona, 384 U.S. 436 (1966), the Court held..."
        entities = preextract_entities(text)
        case_names = [e.name for e in entities if e.entity_type == "Case"]
        # Pelo menos um case deve ser extraído (eyecite ou regex)
        assert any("miranda" in n for n in case_names), f"Got: {case_names}"

    def test_eu_case(self):
        text = "In Case C-148/02 Garcia Avello [2003] ECR I-11613, the ECJ ruled..."
        entities = preextract_entities(text)
        eu_cases = [e for e in entities if e.entity_type == "Case"
                    and e.extraction_method == "regex_eu"]
        assert len(eu_cases) >= 1
        assert any("garcia" in e.name for e in eu_cases)


class TestCourts:

    def test_scotus_variants(self):
        for variant in ["Supreme Court", "SCOTUS", "U.S. Supreme Court"]:
            entities = preextract_entities(f"The {variant} held...")
            courts = [e for e in entities if e.entity_type == "Court"]
            assert any("Supreme Court of the United States" in e.name for e in courts), \
                f"Failed for {variant}"

    def test_ecj_variants(self):
        for variant in ["European Court of Justice", "ECJ", "CJEU"]:
            entities = preextract_entities(f"The {variant} ruled...")
            courts = [e for e in entities if e.entity_type == "Court"]
            assert any("European Union" in e.name for e in courts), f"Failed for {variant}"

    def test_court_has_authority_level(self):
        entities = preextract_entities("The Supreme Court held...")
        court = next((e for e in entities if e.entity_type == "Court"), None)
        assert court is not None
        assert court.authority_level == 5


class TestStatutes:

    def test_amendments(self):
        text = "The Fifth Amendment protects against self-incrimination."
        entities = preextract_entities(text)
        statutes = [e for e in entities if e.entity_type == "Statute"]
        # Após correção A: statutes são lowercase
        assert any("fifth amendment" in e.name for e in statutes)

    def test_usc(self):
        text = "Under 42 U.S.C. § 1983, officials can be sued..."
        entities = preextract_entities(text)
        statutes = [e.name for e in entities if e.entity_type == "Statute"]
        assert any("1983" in s for s in statutes)

    def test_eu_treaty(self):
        text = "Art 189(2) EEC Treaty establishes regulations."
        entities = preextract_entities(text)
        statutes = [e.name for e in entities if e.entity_type == "Statute"]
        assert any("eec treaty" in s or "art 189" in s for s in statutes)

    def test_statutes_lowercase(self):
        # Correção A: "CT-IGC" e "ct-igc" viram a mesma entidade
        text = "The Art 11(3) CT-IGC applies here. See Art 11(3) CT-IGC above."
        entities = preextract_entities(text)
        statutes = [e.name for e in entities if e.entity_type == "Statute"]
        # Todos devem ser lowercase
        assert all(s == s.lower() for s in statutes), f"Got mixed-case: {statutes}"


class TestDeduplication:

    def test_overlapping_spans_dedup(self):
        # "U.S. Supreme Court" contém "Supreme Court" — mantém só a mais longa
        text = "The U.S. Supreme Court decided..."
        entities = preextract_entities(text)
        courts = [e for e in entities if e.entity_type == "Court"]
        # Uma única entrada (não duplicada por sobreposição)
        assert len(courts) == 1


class TestFormatForPrompt:

    def test_empty(self):
        assert "No structured entities" in format_entities_for_prompt([])

    def test_formatted_output(self):
        entities = preextract_entities("The SCOTUS held that the Fifth Amendment applies.")
        formatted = format_entities_for_prompt(entities)
        assert "[Court]" in formatted
        assert "[Statute]" in formatted
