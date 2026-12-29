"""Words that are not letter names: the end of a contraction before a hyphen, English "a-", elided words written onto
the next, "&c.", "C++", and lexicon words inside quotes."""

from __future__ import annotations

import unittest

from scyllasband.lexicon import WORDS, Lexicon
from scyllasband.text_normalizer import normalize_spoken_text


def spoken(text: str, language: str = "en_us") -> str:
    return normalize_spoken_text(text, language=language)


class DashTest(unittest.TestCase):
    def test_the_end_of_a_contraction_is_not_a_letter(self):
        self.assertEqual(spoken("What's-his-name called."), "What's his name called.")
        self.assertEqual(spoken("Don't-care met the I'm-all-right crowd; he'd-be king."), "Don't care met the I'm all right crowd; he'd be king.")
        self.assertEqual(spoken("An x-ray, an e-mail and a T-shirt."), "An ex ray, an ee mail and a tee shirt.")   # letters still are

    def test_english_a_before_a_hyphen_is_the_word(self):
        self.assertEqual(spoken("We were a-going to town, a-huntin' and a-fishin'."), "We were a going to town, a huntin' and a fishin'.")
        self.assertEqual(spoken("A game of whack-a-mole, rock-a-bye, pit-a-pat."), "A game of whack a mole, rock a bye, pit a pat.")
        self.assertEqual(spoken("He spelled c-a-t and J-A-X; a-b tests."), "He spelled see ay t and jay ay X; ay b tests.")   # spelled out
        self.assertEqual(spoken("An A-list actor took vitamin-A."), "An ay list actor took vitamin ay.")                 # a capital is the letter
        self.assertEqual(spoken("y a-t-il", "fr"), normalize_spoken_text("y a-t-il", language="fr"))
        self.assertNotIn("a t il", spoken("y a-t-il", "fr").replace("a té il", ""))                                    # only in English


class ElidedPrefixTest(unittest.TestCase):
    def test_a_prefix_written_onto_the_next_word_is_set_apart(self):
        self.assertEqual(spoken("Th'old oak, t'other day, the river o'erflows."), "Th' old oak, t' other day, the river o'er flows.")
        self.assertEqual(spoken("th' old oak o'er the hills"), "th' old oak o'er the hills")
        self.assertEqual(spoken("both'ered, with'old and 'th'old"), "both'ered, with'old and 'th'old")     # not inside a word
        self.assertEqual(spoken("Th'old oak", "fr"), "Th'old oak")                                         # an English table

    def test_an_elided_word_is_said_in_full_before_a_consonant(self):
        self.assertEqual(spoken("Th' lad took th' road by th' old oak."), "The lad took the road by th' old oak.")
        self.assertEqual(spoken("TH' LAD AND TH' OAK."), "THE LAD AND TH' OAK.")
        self.assertEqual(spoken("th'lad, th'old, th' 9 and th'."), "the lad, th' old, th' nine and th'.")
        self.assertEqual(spoken("i' th' head, both' red"), "i' the head, both' red")                       # a word of its own only
        self.assertEqual(spoken("Th' lad", "fr"), "Th' lad")                                               # an English table

    def test_the_prefixes_have_phones(self):
        vocabulary = {phone: index for index, phone in enumerate("ðtwɛnˈˌʌaɪlɑːɹzeəvsbɜʃʊdfɚkmɒoɔjiəʒ")}
        for dialect in ("en_us", "en_gb"):
            lexicon = Lexicon(vocabulary)
            self.assertEqual(lexicon.lookup("Th'", dialect, initialisms=True), ("ð",))
            self.assertEqual(lexicon.lookup("t'", dialect, initialisms=True), ("t",))
            self.assertEqual("".join(lexicon.lookup("W'en", dialect, initialisms=True)), "wˈɛn")
            self.assertEqual(lexicon.lookup("'ll", dialect, initialisms=True), ("l",))
            self.assertEqual("".join(lexicon.lookup("Br'er", dialect, initialisms=True)), {"en_us": "bɹˈaɪɚ", "en_gb": "bɹˈaɪə"}[dialect])
            self.assertEqual({"th'", "t'", "o'er"} - set(WORDS[dialect]), set())


class TableTest(unittest.TestCase):
    def test_and_so_on_and_the_language(self):
        self.assertEqual(spoken("Paper, pens, &c. were sold; ink &c, and more."), "Paper, pens, et cetera were sold; ink et cetera, and more.")
        self.assertEqual(spoken("Smith & Co. and R&c."), "Smith and Company and R and c.")     # a word of its own only
        self.assertEqual(spoken("P&C AND R&C."), "P AND C AND R AND C.")
        self.assertEqual(spoken("I write C++ and c++, not AC++ or C+."), "I write See plus plus and see plus plus, not AC++ or C+.")


class QuotedWordTest(unittest.TestCase):
    def test_an_entry_applies_inside_quotes_and_brackets(self):
        vocabulary = {phone: index for index, phone in enumerate("ðɡˈɪtlpaˌɛswnʌ")}
        lexicon = Lexicon(vocabulary)
        git = lexicon.lookup("git", "en_us", initialisms=True)
        self.assertIsNotNone(git)
        for token in ('"Git"', "'git'", "(git)", "[Git]", '"git', "git)"):
            self.assertEqual(lexicon.lookup(token, "en_us", initialisms=True), git, token)
        self.assertEqual(lexicon.lookup('"Th\'', "en_us", initialisms=True), ("ð",))       # the entry's own apostrophe stays
        self.assertEqual(lexicon.lookup("'th'", "en_us", initialisms=True), ("ð",))
        self.assertEqual(lexicon.lookup("'ll", "en_us", initialisms=True), ("l",))
        self.assertIsNone(lexicon.lookup('"', "en_us", initialisms=True))
        self.assertIsNone(lexicon.lookup("gits", "en_us", initialisms=True))


if __name__ == "__main__":
    unittest.main()
