"""Reject obvious wrong-script LLM output while retaining technical Latin terms."""
import unicodedata

SCRIPT_RANGES = {
    'si': ((0x0D80, 0x0DFF),),
    'bn': ((0x0980, 0x09FF),),
    'hi': ((0x0900, 0x097F),),
    'ar': ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),
    'ru': ((0x0400, 0x052F),), 'bg': ((0x0400, 0x052F),),
    'el': ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
    'my': ((0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)),
    'th': ((0x0E00, 0x0E7F),),
    'zh': ((0x3400, 0x9FFF), (0x20000, 0x323AF)),
    'ja': ((0x3040, 0x30FF), (0x3400, 0x9FFF), (0xFF66, 0xFF9D)),
    'ko': ((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)),
}


def target_script_valid(text, language):
    ranges = SCRIPT_RANGES.get(language)
    if ranges is None:
        return True
    letters = [c for c in text if c.isalpha() and ord(c) > 127
               and 'LATIN' not in unicodedata.name(c, '')]
    # Numbers, acronyms, borrowed technical names and isolated unit symbols
    # must not be silently changed to satisfy a script heuristic.
    if len(letters) < 3:
        return True
    expected = sum(any(start <= ord(c) <= end for start, end in ranges) for c in letters)
    return expected / len(letters) >= .75
