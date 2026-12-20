from freefall.audio.wer import edit_distance, wer, words


def test_words_lowercase_turkish_i_and_drop_punctuation():
    assert words("İstanbul'a GIT, Slack'te!") == ["istanbul'a", "gıt", "slack'te"]
    assert words("“Merhaba” — dünya...") == ["merhaba", "dünya"]
    assert words("I am", turkish=False) == ["i", "am"]


def test_edit_distance_counts_substitutions_deletions_insertions():
    assert edit_distance([], []) == 0
    assert edit_distance(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert edit_distance(["a", "b", "c"], ["a", "c"]) == 1
    assert edit_distance(["a", "c"], ["a", "b", "c"]) == 1
    assert edit_distance(["a"], []) == 1


def test_wer_on_mixed_speech():
    said = "Şu dosyayı aç, sonra Slack'te meeting notes'u paylaş."
    assert wer(said, "şu dosyayı aç sonra slack'te meeting notes'u paylaş") == (0, 8)
    assert wer(said, "Şu dosyayı aç, sonra Slack'te miting nots'u paylaş.") == (2, 8)
