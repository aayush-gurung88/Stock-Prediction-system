"""Experimental rules for routine Nepali financial-news headlines."""

from scorer import is_nepali, lexicon_score

# These phrases describe administrative processes, not by themselves a market move.
ROUTINE_PHRASES = (
    "छलफल तथा प्रस्तुतिकरण", "मस्यौदा पेश", "प्रगति प्रतिवेदन",
    "अन्तरक्रिया कार्यक्रम", "राय/सुझाव", "राय सुझाव", "समिति गठन",
    "नीति सार्वजनिक", "अवधारणापत्र", "सदस्यता नवीकरण", "नामावली",
    "विवरण उपलब्ध", "सूचना तथा जानकारी", "निक्षेप संकलन बोलकबोल",
)

# An explicit catalyst overrides the routine-notice rule.
EVENT_TERMS = (
    "नाफा", "घाटा", "लाभांश", "बोनस", "हकप्रद", "ब्याजदर", "तरलता",
    "बढ्यो", "बढेको", "घट्यो", "घटेको", "खुम्चि", "विपरित", "कारबाही",
    "फुकुवा", "निलम्बन", "जरिवाना", "नोक्सान", "वृद्धि", "गिरावट",
)


def adjust_research_score(title: str, model_score: float) -> tuple[float, bool]:
    """Neutralize selected administrative headlines lacking a clear catalyst."""
    text = title.casefold()
    if (is_nepali(text)
            and any(phrase in text for phrase in ROUTINE_PHRASES)
            and not any(term in text for term in EVENT_TERMS)
            and lexicon_score(text) == 0):
        return 0.0, True
    return model_score, False
