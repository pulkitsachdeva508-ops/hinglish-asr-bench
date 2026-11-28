import math

import pytest

from asrbench.metrics import EditCounts, align, cer, corpus, real_time_factor, wer, word_errors
from asrbench.normalize import NormalizeOptions, normalize, script_profile


class TestNormalize:
    def test_danda_and_punctuation_are_removed(self):
        assert normalize("नमस्ते, दुनिया। क्या हाल है?") == "नमस्ते दुनिया क्या हाल है"

    def test_nukta_is_folded_whether_precomposed_or_combining(self):
        precomposed = "ज़"  # ज़ as one code point
        combining = "ज़"  # ज + nukta
        assert normalize(precomposed) == normalize(combining) == "ज"
        assert normalize("फ़र्क़") == normalize("फर्क")

    def test_nukta_can_be_kept(self):
        assert normalize("ज़रूर", NormalizeOptions(fold_nukta=False)) != normalize("जरूर", NormalizeOptions(fold_nukta=False))

    def test_chandrabindu_folds_to_anusvara(self):
        assert normalize("हाँ") == normalize("हां")

    def test_devanagari_digits_become_ascii(self):
        assert normalize("साल २०२४") == "साल 2024"

    def test_latin_is_lowercased_and_whitespace_collapsed(self):
        assert normalize("  Meeting   ME  ") == "meeting me"

    def test_script_profile_counts_code_mixing(self):
        p = script_profile("मैं कल Meeting में था, slides भेजो 2 बजे")
        assert (p.devanagari, p.latin, p.arabic, p.other) == (6, 2, 0, 1)
        assert p.latin_share == pytest.approx(2 / 9)

    def test_script_profile_recognises_urdu_script(self):
        # Whisper base, asked for Hindi, sometimes answers in Urdu script (seen on FLEURS)
        p = script_profile("کچھ عڑھوں میں kendra होता")
        assert (p.devanagari, p.latin, p.arabic) == (1, 1, 3)
        assert p.share("arabic") == pytest.approx(3 / 5)


class TestAlign:
    def test_identical(self):
        assert align(["a", "b"], ["a", "b"]) == EditCounts(0, 0, 0, 2)

    def test_counts_each_kind_of_edit(self):
        assert align(["a", "b"], ["a", "x"]) == EditCounts(1, 0, 0, 2)  # substitution
        assert align(["a", "b", "c"], ["a", "c"]) == EditCounts(0, 1, 0, 3)  # deletion
        assert align(["a", "c"], ["a", "b", "c"]) == EditCounts(0, 0, 1, 2)  # insertion

    def test_ties_change_the_split_but_never_the_total(self):
        # "the cat sat on mat" -> "the bat sat mat today" is 3 edits either as S+D+I or as 3 S.
        # Both alignments are minimal; we prefer substitutions on ties, like most toolkits.
        c = align("the cat sat on mat".split(), "the bat sat mat today".split())
        assert c.errors == 3
        assert c.rate == pytest.approx(3 / 5)

    def test_empty_hypothesis_is_all_deletions(self):
        assert align(["a", "b", "c"], []) == EditCounts(0, 3, 0, 3)

    def test_empty_reference(self):
        assert align([], []).rate == 0.0
        assert math.isinf(align([], ["x"]).rate)

    def test_rate_can_exceed_one_with_hallucinations(self):
        assert align(["hi"], ["hi", "and", "welcome", "back"]).rate == 3.0


class TestRates:
    def test_wer_ignores_surface_differences(self):
        assert wer("प्रोसेस और थ्रेड में क्या फ़र्क़ है?", "प्रोसेस और थ्रेड में क्या फर्क है") == 0.0

    def test_script_mismatch_is_a_real_error(self):
        # "meeting" vs "मीटिंग" is not normalised away on purpose
        w = word_errors("मैं कल meeting में था", "मैं कल मीटिंग में था")
        assert (w.substitutions, w.rate) == (1, pytest.approx(0.2))

    def test_cer_is_gentler_than_wer_for_near_misses(self):
        ref, hyp = "deadlock conditions", "deadlok condition"
        assert wer(ref, hyp) == 1.0
        assert cer(ref, hyp) < 0.15

    def test_corpus_rate_weights_by_length(self):
        short = align(["a"], ["b"])  # 100% on 1 word
        long = align(list("abcdefghij"), list("abcdefghij"))  # 0% on 10 words
        assert corpus([short, long]).rate == pytest.approx(1 / 11)  # not the 50% a plain average gives

    def test_real_time_factor(self):
        assert real_time_factor(3.0, 60.0) == pytest.approx(0.05)
        assert math.isnan(real_time_factor(1.0, 0.0))
