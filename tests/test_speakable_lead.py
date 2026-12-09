from features.speakable_reply import completed_speech


def test_block_at_start_is_spoken():
    answer = "**Spoken answer**\nThe fix is in, sir.\n\nDetails follow here.\n- path/to/file.py"
    assert completed_speech(answer) == ("The fix is in, sir.", False)


def test_block_at_end_still_spoken():
    answer = "Details here.\n\n**Spoken answer**\nAll done, sir, with one warning."
    assert completed_speech(answer)[0] == "All done, sir, with one warning."


def test_start_block_yes_no_question():
    answer = "**Spoken yes/no question**\nShall I proceed, sir?\n\nWritten context."
    assert completed_speech(answer) == ("Shall I proceed, sir?", True)


def test_block_inside_code_fence_at_start_is_not_read():
    answer = "```\n**Spoken answer**\nnot this\n```\nDetails."
    assert completed_speech(answer) == ("", False)


def test_no_block_is_silent():
    assert completed_speech("Just a written reply.") == ("", False)
