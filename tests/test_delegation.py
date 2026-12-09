from features.delegation import FEATURE


class _J:
    address = "sir"


def test_delegation_feature_contract():
    assert FEATURE.id == "delegation"
    assert FEATURE.instructions is not None


def test_delegation_instructions_require_sub_agents_and_no_spoken_agent_word():
    text = FEATURE.instructions(_J())
    assert "sub-agents" in text
    assert "background sub-agent" in text
    assert "Do not reply with the results until each task's sub-agent has completed" in text
    assert "one after another" in text
    assert "Never use the word \"agent\" in spoken lines" in text
    assert "That's done, sir." in text
