import unittest

from research_scorer import adjust_research_score


class ResearchScorerTests(unittest.TestCase):
    def test_routine_notice_is_neutral(self):
        self.assertEqual(adjust_research_score("बोर्डको प्रगति प्रतिवेदन सम्बन्धमा", 0.7), (0.0, True))

    def test_routine_with_explicit_loss_is_not_neutralized(self):
        self.assertEqual(adjust_research_score("कम्पनी घाटा भएको प्रगति प्रतिवेदन", -0.5), (-0.5, False))

    def test_english_and_unmatched_headlines_are_unchanged(self):
        self.assertEqual(adjust_research_score("Company profit increased", 0.5), (0.5, False))
        self.assertEqual(adjust_research_score("बजारमा गिरावट", -0.5), (-0.5, False))


if __name__ == "__main__":
    unittest.main()
