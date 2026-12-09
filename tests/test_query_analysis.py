from core.query_analysis import analyze_query
from helpers.query_bench import build_cases, run


def test_word_aware_frame_preserves_target_and_removes_explicit_exclusion():
    frame = analyze_query("Don't work on voice now; improve memory accurecy first.")
    assert frame.intent == "priority" and frame.action == "implement"
    assert frame.terms == ("memory", "accuracy")
    assert frame.excluded_terms == ("voice",)
    assert frame.retrieval_query == "memory accuracy"
    assert frame.priority == 85 and frame.output_mode == "implementation"
    assert frame.spelling_corrections == (("accurecy", "accuracy"),)


def test_correction_output_followup_and_ambiguity_are_distinct():
    correction = analyze_query("Actually, compare local RAG versus hosted search")
    assert correction.correction and correction.action == "compare" and correction.output_mode == "comparison"
    followup = analyze_query("continue")
    assert followup.follow_up and not followup.retrieve and not followup.ambiguous
    vague = analyze_query("Fix that")
    assert vague.action == "fix" and vague.ambiguous and not vague.retrieve


def test_social_and_memory_control_do_not_trigger_ambient_retrieval():
    assert not analyze_query("Thanks").retrieve
    assert not analyze_query("Remember that accuracy matters").retrieve
    assert not analyze_query("Forget the old note").retrieve
    assert analyze_query("Explain memory accuracy").retrieve


def test_query_analysis_eval_has_200_cases_and_clears_accuracy_gates():
    assert len(build_cases()) >= 200
    result = run()
    assert result["accuracy"] >= .97
    assert result["category_accuracy"]["exclusion"] >= .99
    assert result["category_accuracy"]["correction"] >= .99
    assert result["p95_ms"] < 5

