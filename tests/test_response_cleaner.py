"""Tests for response_cleaner — ensures prompt leakage is removed."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.response_cleaner import clean_response


def test_clean_eot_token():
    raw = "The answer is X.<|end_of_text|>"
    cleaned, was = clean_response(raw)
    assert cleaned == "The answer is X."
    assert was is True


def test_clean_question_leak():
    raw = "The principle of due process applies.\nQuestion: What is the next?"
    cleaned, was = clean_response(raw)
    assert "Question:" not in cleaned
    assert was is True


def test_clean_example_leak():
    raw = "First Amendment protects free speech.\n\nExample Question: ..."
    cleaned, was = clean_response(raw)
    assert "Example Question" not in cleaned
    assert was is True


def test_clean_context_leak():
    raw = "Strict scrutiny applies.\nContext: This case is..."
    cleaned, was = clean_response(raw)
    assert "Context:" not in cleaned
    assert was is True


def test_final_response_marker_strips_preamble():
    raw = "Some preamble.\nFinal response: The actual answer is here."
    cleaned, was = clean_response(raw)
    assert cleaned == "The actual answer is here."
    assert was is True


def test_no_leakage_passthrough():
    raw = "Strict scrutiny is the highest standard. Thanks for asking!"
    cleaned, was = clean_response(raw)
    assert cleaned == raw
    assert was is False


def test_empty_string():
    cleaned, was = clean_response("")
    assert cleaned == ""
    assert was is False


def test_combined_leaks():
    raw = ("Final response: The 25th Amendment provides for presidential "
           "succession. Thanks for asking!\n\n"
           "Question: What does the 14th Amendment say?<|end_of_text|>")
    cleaned, was = clean_response(raw)
    assert "Final response:" not in cleaned
    assert "Question:" not in cleaned
    assert "<|end_of_text|>" not in cleaned
    assert "25th Amendment" in cleaned
    assert "Thanks for asking" in cleaned
    assert was is True


def test_double_final_response():
    raw = "Final response: First answer.\n\nFinal response: Second answer."
    cleaned, was = clean_response(raw)
    # First "Final response:" is consumed; second triggers end-cut
    assert cleaned == "First answer."
    assert was is True


def test_real_leak_sample_1():
    """Sample real do v1 com leakage observado."""
    raw = (
        " The 25th Amendment of the U.S. Constitution addresses presidential "
        "succession. Thanks for asking!<|end_of_text|>"
    )
    cleaned, was = clean_response(raw)
    assert "<|end_of_text|>" not in cleaned
    assert cleaned.endswith("Thanks for asking!")
    assert was is True


def test_real_leak_sample_2():
    raw = (
        " Strict scrutiny is the standard for fundamental rights. "
        "Thanks for asking!\n\n"
        "Question: What about rational basis review?\n"
        "Final response: Rational basis is..."
    )
    cleaned, was = clean_response(raw)
    assert "Question:" not in cleaned
    assert "Rational basis" not in cleaned
    assert "Strict scrutiny" in cleaned
    assert was is True


# ---- v2 → v3: novos cortes para leakage residual ----------------------------

def test_clean_doc_name_leak():
    raw = (
        "The principle is well established. Thanks for asking!\n\n"
        "doc_name: Doc3.pdf\n"
        "fusion_channels: ['bm25','vector']\n"
    )
    cleaned, was = clean_response(raw)
    assert "doc_name:" not in cleaned
    assert "fusion_channels" not in cleaned
    assert "well established" in cleaned
    assert was is True


def test_clean_fusion_channels_leak():
    raw = "Answer body here.\nfusion_channels: ['vector']"
    cleaned, was = clean_response(raw)
    assert "fusion_channels" not in cleaned
    assert cleaned == "Answer body here."
    assert was is True


def test_clean_fusion_ranks_leak():
    raw = "Answer body.\nfusion_ranks: {'bm25': 6,'vector': 7}"
    cleaned, was = clean_response(raw)
    assert "fusion_ranks" not in cleaned
    assert was is True


def test_clean_jobname_leak():
    raw = (
        "Lüth's freedom of speech matters here. Thanks for asking!\n\n"
        "JOBNAME: Doc4 PAGE: 1 SESS: 2588 OUTPUT: Thu Jul 3 15:11:47 2008\n"
        "Some chunk text..."
    )
    cleaned, was = clean_response(raw)
    assert "JOBNAME:" not in cleaned
    assert "freedom of speech" in cleaned
    assert was is True


def test_clean_relevant_entities_section_leak():
    raw = (
        "The EC Treaty established the European Community. Thanks for asking!\n\n"
        "## Relevant entities\n\n"
        "- **ec treaty** (Statute). Foundational legal document..."
    )
    cleaned, was = clean_response(raw)
    assert "## Relevant entities" not in cleaned
    # Bullet content from the leaked KG section must be removed
    assert "(Statute)" not in cleaned
    assert "Foundational legal document" not in cleaned
    assert "European Community" in cleaned
    assert was is True


def test_clean_relationships_section_leak():
    raw = (
        "The Treaty defines key obligations.\n\n"
        "## Relationships\n\n"
        "- The Court of Justice interprets the EC Treaty..."
    )
    cleaned, was = clean_response(raw)
    assert "## Relationships" not in cleaned
    assert "Court of Justice" not in cleaned
    assert was is True


def test_clean_source_prose_facts_leak():
    raw = (
        "Distance denotes separation between legal frameworks.\n\n"
        "Source: prose_facts\n"
        "n_facts: 1\n"
        "seeds: ['LegalElement:distance']\n"
        "edge_ids: ['e_000593']\n"
    )
    cleaned, was = clean_response(raw)
    assert "Source: prose_facts" not in cleaned
    assert "n_facts" not in cleaned
    assert "seeds:" not in cleaned
    assert "edge_ids" not in cleaned
    assert "Distance denotes" in cleaned
    assert was is True


def test_clean_context_source_leak():
    raw = "An answer.\ncontext: source = retrieval"
    cleaned, was = clean_response(raw)
    assert "context: source" not in cleaned
    assert was is True


def test_clean_document_label_leak():
    raw = "An answer about the issue.\nDocument: Doc2.pdf chunk-id 17"
    cleaned, was = clean_response(raw)
    assert "Document:" not in cleaned
    assert was is True


def test_clean_repeated_doc_pdf_blocks_leak():
    raw = (
        "The Maastricht Treaty is referenced in relation to the EC Treaty. "
        "Thanks for asking!\n"
        "Doc1.pdf: The Maastricht Treaty is commonly referenced...\n"
        "Doc3.pdf: The EC Treaty is foundational...\n"
    )
    cleaned, was = clean_response(raw)
    assert "Doc1.pdf:" not in cleaned
    assert "Doc3.pdf:" not in cleaned
    assert "Maastricht Treaty" in cleaned
    assert was is True


# ---- v3 → v4: novos cortes para leakage residual ---------------------------

def test_clean_h1_relevant_entities_section_leak():
    """v3 → v4: heading nível 1 (`# Relevant entities`) também precisa cortar."""
    raw = (
        "Brown v. Board recognized segregation's harm. Thanks for asking!\n\n"
        "# Relevant entities\n\n"
        "- **doll studies** (LegalConcept). Psychological studies..."
    )
    cleaned, was = clean_response(raw)
    assert "# Relevant entities" not in cleaned
    assert "(LegalConcept)" not in cleaned
    assert "Brown v. Board" in cleaned
    assert was is True


def test_clean_h1_relationships_section_leak():
    raw = (
        "Doll studies informed the ruling.\n\n"
        "# Relationships\n\n"
        "- The doll studies cite ..."
    )
    cleaned, was = clean_response(raw)
    assert "# Relationships" not in cleaned
    assert "The doll studies cite" not in cleaned
    assert was is True


def test_clean_h1_context_heading_leak():
    raw = (
        "Some answer text. Thanks for asking!\n\n"
        "# Context: prose_facts\n\n"
        "more leaked content..."
    )
    cleaned, was = clean_response(raw)
    assert "# Context:" not in cleaned
    assert "leaked content" not in cleaned
    assert "Some answer text" in cleaned
    assert was is True


def test_clean_note_response_generated_based_on_leak():
    raw = (
        "The non-discrimination prohibition applies. Thanks for asking!\n\n"
        "Note: This response is generated based on the following context:\n"
        "Doc1.pdf chunk 12..."
    )
    cleaned, was = clean_response(raw)
    assert "Note:" not in cleaned
    assert "Doc1.pdf chunk" not in cleaned
    assert "non-discrimination" in cleaned
    assert was is True


def test_clean_note_response_formal_leak():
    raw = (
        "The judgment held that... \nNote: This response is in a formal style "
        "to match the LegalQuery convention."
    )
    cleaned, was = clean_response(raw)
    assert "Note:" not in cleaned
    assert "formal style" not in cleaned
    assert was is True


def test_clean_final_response_not_repeated_leak():
    raw = (
        "Doll studies were psychological tests cited by the court.\n"
        "The final response has not been repeated."
    )
    cleaned, was = clean_response(raw)
    assert "final response has not been repeated" not in cleaned
    assert "Doll studies" in cleaned
    assert was is True


def test_clean_query_not_generated_leak():
    raw = (
        "Equal protection was extended in landmark cases.\n"
        "The query has not been generated by the expert."
    )
    cleaned, was = clean_response(raw)
    assert "query has not been generated" not in cleaned
    assert "Equal protection" in cleaned
    assert was is True


def test_clean_real_local_dev_combined_v3_to_v4():
    """Caso real combinado vindo de local_dev_v1.json (v3_final)."""
    raw = (
        " Doll studies demonstrated the negative impact of segregation. "
        "Thanks for asking!\n"
        "Note: This response is in a formal style consistent with the "
        "LegalQuery format. The final response has not been repeated. "
        "The query has not been generated by the expert. \n\n"
        "# Context: prose_facts\n\n"
        "# Relevant entities\n\n"
        "- **doll studies** (LegalConcept). Psychological studies..."
    )
    cleaned, was = clean_response(raw)
    for forbidden in [
        "Note:", "final response has not been repeated",
        "query has not been generated", "# Context", "# Relevant entities",
        "(LegalConcept)",
    ]:
        assert forbidden not in cleaned, f"residual leak: {forbidden}"
    assert "Doll studies demonstrated" in cleaned
    assert was is True


def test_clean_inline_relevant_entities_after_thanks():
    """Real residual from v4 local_test (qid=gq_5e8183b1a6): heading on the
    same line after the answer text, separated only by spaces."""
    raw = (
        "The bridge theory posits seamless integration. Thanks for asking!  "
        "# Relevant entities\n- **bridge theory** (LegalDoctrine). ..."
    )
    cleaned, was = clean_response(raw)
    assert "# Relevant entities" not in cleaned
    assert "(LegalDoctrine)" not in cleaned
    assert "bridge theory posits" in cleaned
    assert was is True


def test_clean_real_multihop_test_v3_to_v4():
    """Caso real vindo de multihop_test_v1.json (v3_final)."""
    raw = (
        "Direct effect should apply in the context of the second and third "
        "pillar. Thanks for asking!\n\n"
        "Note: This response is generated based on the following context:\n"
        "Doc12.pdf chunk-id 88..."
    )
    cleaned, was = clean_response(raw)
    assert "Note:" not in cleaned
    assert "chunk-id" not in cleaned
    assert "Direct effect should apply" in cleaned
    assert was is True


def test_full_v2_residual_combined():
    """Caso real combinando vários leaks observados em v2_clean/local_test_v1.json."""
    raw = (
        " Citizens may directly participate, but progress is gradual but eventually "
        "promising. Thanks for asking! \n\n"
        "doc_name: Doc3.pdf\n"
        "fusion_channels: ['bm25','vector']\n"
        "fusion_ranks: {'bm25': 6,'vector': 7}\n\n"
        "In order to ensure the effectiveness of the principle of democracy, "
        "the Union should adopt a procedure...\n"
    )
    cleaned, was = clean_response(raw)
    assert "doc_name:" not in cleaned
    assert "fusion_channels" not in cleaned
    assert "fusion_ranks" not in cleaned
    assert "Doc3.pdf" not in cleaned
    assert "Citizens may directly participate" in cleaned
    assert "Thanks for asking" in cleaned
    assert was is True
