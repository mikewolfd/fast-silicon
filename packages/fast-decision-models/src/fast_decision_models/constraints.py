"""Fast deterministic CPU constraint extraction and verification for Precise IF."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
import re
from typing import Any

__all__ = [
    "ConstraintCheckResult",
    "ConstraintSpec",
    "check_candidate_constraints",
    "extract_constraints",
    "filter_or_rank_candidates",
]

_WORD_RE = re.compile(r"\w+")
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_INLINE_CODE_RE = re.compile(r"`([^`\n]{1,300})`")
_DOUBLE_QUOTE_RE = re.compile(r'"([^"\n]{1,400})"|“([^”\n]{1,400})”')
_SINGLE_QUOTE_RE = re.compile(
    r"(?:^|(?<=[\s(\[:,]))(?:'([^'\n]{1,300})'|‘([^’\n]{1,300})’)(?=$|[\s)\],.;:?!])"
)
_QTOKEN_RE = re.compile(r"\bQTOKEN_(\d+)_QEND\b")
_HORIZ_WS_RE = re.compile(r"[ \t]+")

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_FREQ_WORDS: dict[str, int] = {
    **_NUMBER_WORDS,
    "once": 1,
    "twice": 2,
    "thrice": 3,
}

_COUNT_PAT = (
    r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
)
_FREQ_COUNT_PAT = rf"(?:{_COUNT_PAT}|once|twice|thrice)"

_SKIP_UNQUOTED_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "following",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "response",
        "sentence",
        "that",
        "the",
        "these",
        "this",
        "those",
        "to",
        "word",
        "words",
        "your",
    }
)

_NON_LITERAL_POS_PHRASES: frozenset[str] = frozenset(
    {
        "a verb",
        "an adverb",
        "a noun",
        "an adjective",
        "a greeting",
        "a question",
        "a title",
        "a heading",
        "a list",
        "a number",
        "a capital letter",
        "an uppercase letter",
        "a lowercase letter",
        "an emoji",
        "a quote",
        "a summary",
        "an introduction",
        "a conclusion",
    }
)

_PER_UNIT_GUARD_RE = re.compile(
    r"\b(?:for\s+each|per\s+(?:category|section|item|question|topic|point|row|paragraph|group|entry))\b",
    re.I,
)

# Pre-compiled word-count patterns
_WC_RANGE_PATS = (
    re.compile(rf"\bbetween\s+({_COUNT_PAT})\s+and\s+({_COUNT_PAT})\s+words?\b", re.I),
    re.compile(r"\b(\d+)\s+to\s+(\d+)\s+words?\b", re.I),
)
_WC_EXACT_RE = re.compile(rf"\bexactly\s+({_COUNT_PAT})\s+words?\b", re.I)
_WC_UPPER_INC_PATS = (
    re.compile(
        rf"\b(?:at\s+most|no\s+more\s+than|not\s+more\s+than|no\s+longer\s+than|"
        rf"maximum(?:\s+of)?|max\.?|up\s+to|not\s+exceed(?:ing)?)\s+({_COUNT_PAT})\s+words?\b",
        re.I,
    ),
    re.compile(
        rf"\b(?:don't|do\s+not|doesn't|does\s+not|cannot|can't|should\s+not|must\s+not)\s+"
        rf"want\s+anything\s+longer\s+than\s+({_COUNT_PAT})\s+words?\b",
        re.I,
    ),
    re.compile(rf"\b({_COUNT_PAT})\s+or\s+(?:fewer|less)\s+words?\b", re.I),
    re.compile(rf"\b(?:in\s+)?({_COUNT_PAT})\s+words?\s+or\s+(?:fewer|less)\b", re.I),
)
_WC_LOWER_INC_PATS = (
    re.compile(
        rf"\b(?:at\s+least|no\s+(?:fewer|less)\s+than|not\s+(?:fewer|less)\s+than|minimum(?:\s+of)?|min\.?)\s+({_COUNT_PAT})\s+words?\b",
        re.I,
    ),
    re.compile(r"\b(\d+)\+\s+words?\b", re.I),
    re.compile(rf"\b({_COUNT_PAT})\s+or\s+more\s+words?\b", re.I),
    re.compile(rf"\b({_COUNT_PAT})\s+words?\s+or\s+more\b", re.I),
    re.compile(r"\b(?:number\s+of\s+words|word\s+count)[^\n.!?]{0,40}?\bshould\s+be\s+(\d+)\s+or\s+more\b", re.I),
)
_WC_UPPER_LT_RE = re.compile(
    rf"(?<!no )(?<!not )\b(?:(?:less|fewer)\s+than|under)\s+({_COUNT_PAT})\s+words?\b",
    re.I,
)
_WC_LOWER_GT_RE = re.compile(
    rf"(?<!no )(?<!not )\b(?:(?:more|greater|longer)\s+than|over)\s+({_COUNT_PAT})\s+words?\b",
    re.I,
)
_UNIQUE_WORDS_RE = re.compile(rf"\b(?:at\s+least|minimum\s+of)\s+({_COUNT_PAT})\s+unique\s+words?\b", re.I)
_WORD_REPEAT_RE = re.compile(
    rf"\b(?:should\s+not|do\s+not|don't|must\s+not|never)\s+repeat\s+any\s+word\s+more\s+than\s+({_COUNT_PAT})\s+times?\b",
    re.I,
)


def _compile_unit_patterns(unit_regex: str) -> dict[str, Any]:
    return {
        "range": (
            re.compile(rf"\bbetween\s+({_COUNT_PAT})\s+and\s+({_COUNT_PAT})\s+{unit_regex}\b", re.I),
            re.compile(rf"\b(\d+)\s+to\s+(\d+)\s+{unit_regex}\b", re.I),
        ),
        "eq": re.compile(rf"\bexactly\s+({_COUNT_PAT})\s+(?:[A-Za-z0-9_-]+\s+){{0,4}}?{unit_regex}\b", re.I),
        "le": re.compile(
            rf"\b(?:at\s+most|no\s+more\s+than|not\s+more\s+than|maximum(?:\s+of)?|max\.?|up\s+to)\s+({_COUNT_PAT})\s+{unit_regex}\b",
            re.I,
        ),
        "ge": (
            re.compile(
                rf"\b(?:at\s+least|no\s+(?:fewer|less)\s+than|not\s+(?:fewer|less)\s+than|minimum(?:\s+of)?|min\.?)\s+({_COUNT_PAT})\s+{unit_regex}\b",
                re.I,
            ),
            re.compile(rf"\b({_COUNT_PAT})\s+or\s+more\s+{unit_regex}\b", re.I),
        ),
        "lt": re.compile(
            rf"(?<!no )(?<!not )\b(?:(?:less|fewer)\s+than|under)\s+({_COUNT_PAT})\s+{unit_regex}\b",
            re.I,
        ),
        "gt": re.compile(
            rf"(?<!no )(?<!not )\b(?:(?:more|greater)\s+than|over)\s+({_COUNT_PAT})\s+{unit_regex}\b",
            re.I,
        ),
        "bare": re.compile(
            rf"\b(?:must\s+contain|should\s+contain|contain|have|include|write|respond\s+(?:with|in)|"
            rf"reply\s+(?:with|in)|use|give|list\s+of|consist\s+of|split\s+into|divided\s+into)\s+"
            rf"({_COUNT_PAT})\s+{unit_regex}\b",
            re.I,
        ),
    }


_SENTENCE_UNIT_PATS = _compile_unit_patterns(r"sentences?")
_PARAGRAPH_UNIT_PATS = _compile_unit_patterns(r"paragraphs?")
_SECTION_UNIT_PATS = _compile_unit_patterns(r"sections?")
_BULLET_UNIT_PATS_A = _compile_unit_patterns(
    r"(?:markdown\s+)?(?:numbered\s+)?(?:bullet\s*points?|bullets?|bulleted\s+(?:items?|points?))"
)
_BULLET_UNIT_PATS_B = _compile_unit_patterns(r"numbered\s+(?:points?|items?|list\s+items?)")

_PARA_SEP_RE = re.compile(
    r"\bseparate[d]?\s+(?:the\s+|each\s+)?(?:paragraphs?|sections?)\s+(?:with|by|using)\s+"
    r"(?:the\s+(?:markdown\s+)?divider[:\s]*)?(\*\*\*|---|===|QTOKEN_\d+_QEND|two\s+new\s*lines?|double\s+new\s*lines?|blank\s+lines?|a?\s*new\s*line)",
    re.I,
)
_PARA_DIVIDER_RE = re.compile(r"\bmarkdown\s+divider\s*:\s*\*\*\*", re.I)

_BULLET_STAR_RE = re.compile(
    r"\b(?:denoted|indicated|marked)\s+by\s*:?\s*\n?\s*\*(?:\s|$|[.,;])|"
    r"\buse\s+QTOKEN_\d+_QEND\s+to\s+indicate\s+each\s+bullet",
    re.I,
)
_BULLET_STAR_Q_RE = re.compile(r"\buse\s+(QTOKEN_\d+_QEND)\s+to\s+indicate\s+each\s+bullet", re.I)
_BULLET_DASH_RE = re.compile(r"\b(?:denoted|indicated|marked)\s+by\s*:?\s*\n?\s*-(?:\s|$|[.,;])", re.I)
_BULLET_NUMBERED_RE = re.compile(r"\bnumbered\b", re.I)

_JSON_DIRECTIVE_PATS = (
    re.compile(
        r"\b(?:output|respond|reply|answer|return|format|write|provide|produce|entire\s+(?:output|response))\s+"
        r"(?:the\s+(?:output|response|answer|result)\s+)?(?:only\s+)?(?:in|as|with|using)\s+(?:a\s+)?(?:valid\s+)?json\b",
        re.I,
    ),
    re.compile(r"\b(?:wrap|put)\s+[^\n.!?]{0,40}?\bin(?:to)?\s+(?:a|one)\s+json\s+block\b", re.I),
    re.compile(r"\b(?:must|should)\s+(?:be|return|output|produce)\s+(?:a\s+)?(?:valid\s+)?json\b", re.I),
    re.compile(
        r"(?<!parse )(?<!validate )(?<!check )(?<!verify )(?<!is )(?<!whether )(?<!what )(?<!explain )(?<!invalid )(?<!not )\bvalid\s+json\b",
        re.I,
    ),
    re.compile(
        r"(?<!parse )(?<!validate )(?<!check )(?<!verify )(?<!what )(?<!explain )(?<!about )(?<!invalid )\bjson\s+(?:only|format)\b",
        re.I,
    ),
)
_JSON_NO_FENCES_RE = re.compile(
    r"\b(?:no\s+markdown(?:\s+fences?)?|without\s+markdown(?:\s+fences?)?|"
    r"no\s+code\s*(?:blocks?|fences?)|no\s+backticks|raw\s+json|"
    r"json\s+only|only\s+(?:valid\s+)?json|do\s+not\s+wrap\s+in\s+(?:markdown|code|backticks))\b",
    re.I,
)
_JSON_OBJ_RE = re.compile(r"\bjson\s+object\b", re.I)
_JSON_ARR_RE = re.compile(r"\bjson\s+(?:array|list)\b", re.I)

_KW_SPLIT_RE = re.compile(r"\s*,\s*|\s+\band\b\s+|\s+\bor\b\s+")
_KW_FREQ_CLAUSE = (
    rf"(?:(?:for\s+)?(at\s+least|at\s+most|less\s+than|fewer\s+than|more\s+than|greater\s+than|exactly)\s+"
    rf"({_FREQ_COUNT_PAT})(?:\s+times?)?|"
    rf"(once|twice|thrice)|"
    rf"({_COUNT_PAT})\s+(?:or\s+more\s+)?times?)"
)
_KW_FREQ_PATS = (
    re.compile(
        rf"\b(?:include|contain|use|mention)\s+(?:the\s+)?(?:keyword|word|phrase)\s+(QTOKEN_\d+_QEND|[A-Za-z0-9_-]+)\s+{_KW_FREQ_CLAUSE}\b",
        re.I,
    ),
    re.compile(
        rf"\b(?:the\s+)?(?:keyword|word|phrase)\s+(QTOKEN_\d+_QEND|[A-Za-z0-9_-]+)\s+(?:should|must)\s+appear\s+{_KW_FREQ_CLAUSE}\b",
        re.I,
    ),
)
_LETTER_FREQ_RE = re.compile(
    rf"\b(?:the\s+)?letter\s+(QTOKEN_\d+_QEND|[A-Za-z])\s+(?:should|must)\s+appear\s+"
    rf"(at\s+least|at\s+most|less\s+than|fewer\s+than|more\s+than|greater\s+than|exactly)\s+({_FREQ_COUNT_PAT})(?:\s+times?)?\b",
    re.I,
)
_FORB_KW_PATS = (
    re.compile(
        r"\b(?:do\s+not|don't|must\s+not|should\s+not|never|avoid(?:\s+using)?|without(?:\s+using)?)\s+"
        r"(?:include|including|contain|containing|use|using|mention|mentioning|say|saying)?\s*"
        r"(?:the\s+)?(?:following\s+|exact\s+)?(?:keywords?|words?|phrases?)\s*[:\-]?\s*"
        r"((?:QTOKEN_\d+_QEND|[A-Za-z0-9_-]+)(?:\s*(?:,|or|and)\s*(?:QTOKEN_\d+_QEND|[A-Za-z0-9_-]+))*)",
        re.I,
    ),
    re.compile(
        r"\b(?:the\s+)?(?:keywords?|words?|phrases?)\s+((?:QTOKEN_\d+_QEND)(?:\s*(?:,|or|and)\s*QTOKEN_\d+_QEND)*)\s+"
        r"(?:should|must)\s+not\s+(?:appear|be\s+(?:used|included|mentioned))\b",
        re.I,
    ),
    re.compile(
        r"\b(?:do\s+not|don't|must\s+not|should\s+not|never)\s+(?:include|contain|mention|use|say)\s+"
        r"((?:QTOKEN_\d+_QEND)(?:\s*(?:,|or|and)\s*QTOKEN_\d+_QEND)*)",
        re.I,
    ),
)
_FORB_CHAR_RE = re.compile(
    r"\b(?:avoid|do\s+not\s+use|don't\s+use|must\s+not\s+use|should\s+not\s+use|without(?:\s+using)?|never\s+use)\s+"
    r"(?:the\s+)?(?:letter|character|symbol)\s+(QTOKEN_\d+_QEND|[A-Za-z0-9!?,.;:#@$%&*])\b",
    re.I,
)
_NO_COMMA_RE = re.compile(
    r"\b(?:do\s+not|don't|not\s+allowed\s+to|should\s+not|must\s+not|never|refrain\s+from|avoid)\s+"
    r"(?:use|using|include|including|contain|containing)\s+(?:any\s+)?commas?\b"
    r"|\b(?:without\s+(?:using\s+)?(?:any\s+)?commas?|no\s+commas?(?:\s+allowed)?)\b",
    re.I,
)
_REQ_KW_PATS = (
    re.compile(
        r"\b(?:must|should|needs\s+to|has\s+to)?\s*(?:include|contain)\s+(?:the\s+)?(?:following\s+|exact\s+)?(?:keywords?|words?|phrases?)\s*[:\-]?\s*"
        r"((?:QTOKEN_\d+_QEND)(?:\s*(?:,|and)\s*QTOKEN_\d+_QEND)*)",
        re.I,
    ),
    re.compile(
        r"\b(?:must|should|needs\s+to|has\s+to)?\s*(?:include|contain)\s+(?:the\s+)?(?:following\s+|exact\s+)?(?:keywords?|words?)\s*[:\-]?\s*"
        r"([A-Za-z0-9_-]+(?:\s*,\s*[A-Za-z0-9_-]+)*(?:\s*,?\s*and\s+[A-Za-z0-9_-]+)?)(?=[.,;\n]|$|\s+(?:and\s+(?:should|must|do\s+not)|without|in\s+your))",
        re.I,
    ),
    re.compile(
        r"\b(?:must|should)\s+(?:include|contain)\s+(QTOKEN_\d+_QEND(?:\s*(?:,|and)\s*QTOKEN_\d+_QEND)*)",
        re.I,
    ),
    re.compile(
        r"\bmention\s+(QTOKEN_\d+_QEND(?:\s*(?:,|and)\s*QTOKEN_\d+_QEND)*)\s+in\s+(?:the|your)\s+(?:response|reply|answer|post|essay|story)\b",
        re.I,
    ),
)
_NEG_PREFIX_RE = re.compile(r"\b(?:not|n't|never|without|avoid)\s*$")

_START_Q_RE = re.compile(
    r"\b(?:start|begin)\s+(?:(?:your|the)\s+(?:entire\s+|whole\s+)?(?:response|answer|reply|output)\s+)?with\s+"
    r"(?:(?:this|the)\s+(?:exact\s+)?(?:phrase|word|sentence|prefix|greeting|line)\s*(?:of\s+)?[:\-]?\s*)?(QTOKEN_\d+_QEND)\b",
    re.I,
)
_START_UNQ_RE = re.compile(
    r"\b(?:start|begin)\s+(?:(?:your|the)\s+(?:entire\s+|whole\s+)?(?:response|answer|reply|output)\s+)?with\s+"
    r"(?:this|the)\s+exact\s+(?:phrase|word|prefix)\s*[:\-]\s*([^\n]+)",
    re.I,
)
_END_Q_RE = re.compile(
    r"\b(?:end|finish|conclude)\s+(?:(?:your|the)\s+(?:entire\s+|whole\s+)?(?:response|answer|reply|output|poem|story|essay)\s+)?"
    r"with\s+(?:(?:this|the)\s+(?:exact\s+)?(?:phrase|word|sentence|suffix|line)\s*(?:of\s+)?[:\-]?\s*)?(QTOKEN_\d+_QEND)\b",
    re.I,
)
_END_LAST_RE = re.compile(
    r"\b(?:very\s+)?last\s+(?:sentence|line|phrase)\s+of\s+(?:your|the)\s+(?:response|answer|reply|output)\s+"
    r"(?:should|must)\s+be\s+(QTOKEN_\d+_QEND)\b",
    re.I,
)
_END_UNQ_RE = re.compile(
    r"\b(?:end|finish|conclude)\s+(?:(?:your|the)\s+(?:entire\s+|whole\s+)?(?:response|answer|reply|output|poem|story|essay)\s+)?"
    r"with\s+(?:this|the)\s+exact\s+(?:phrase|word|suffix)\s*[:\-]\s*([^\n]+)",
    re.I,
)
_QUOT_WRAP_RE = re.compile(
    r"\b(?:wrap|enclose|surround)\s+(?:the\s+|your\s+)?(?:entire|whole)\s+(?:response|answer|output|reply)\s+"
    r"(?:in|with)\s+(?:double\s+)?(?:quotes|quotations?\s+marks)\b"
    r"|\bput\s+(?:double\s+)?(?:quotes|quotations?\s+marks)\s+around\s+(?:the\s+|your\s+)?(?:entire|whole)\s+(?:response|answer|output|reply)\b",
    re.I,
)
_UPPER_PATS = (
    re.compile(
        r"\b(?:entire\s+(?:response|answer|output|reply)|respond|reply|write|answer)\s+(?:must\s+be\s+|should\s+be\s+)?in\s+all\s+(?:uppercase|capital\s+letters|caps)\b",
        re.I,
    ),
    re.compile(r"\bno\s+lowercase\s+letters(?:\s+allowed)?\b", re.I),
    re.compile(r"\ball\s+uppercase\s+only\b|\bonly\s+uppercase(?:\s+letters)?\b|\bin\s+all\s+uppercase\b", re.I),
    re.compile(
        r"(?<!words with )(?<!highlight )(?<!key abilities with )\bin\s+all\s+capital\s+letters\b(?!\s+to\s+highlight)(?!\s+appear)",
        re.I,
    ),
    re.compile(r"\buse\s+all\s+(?:capital\s+letters|uppercase)\b", re.I),
    re.compile(
        r"\bonly\s+use\s+capital\s+letters\s+in\s+(?:your|the)\s+entire\s+(?:response|answer|reply|output)\b",
        re.I,
    ),
    re.compile(r"\bcapitalize\s+(?:all\s+(?:your\s+)?words|every\s+letter)\b", re.I),
)
_LOWER_PATS = (
    re.compile(
        r"\b(?:entire\s+(?:response|answer|output|reply)|respond|reply|write|answer)\s+(?:must\s+be\s+|should\s+be\s+)?in\s+all\s+lower\s*case(?:\s+letters)?\b",
        re.I,
    ),
    re.compile(r"\ball\s+in\s+lower\s*case(?:\s+letters)?\b|\ball\s+letters\s+lowercased\b", re.I),
    re.compile(r"\b(?:should|must)\s+not\s+contain\s+(?:any\s+)?(?:capital|uppercase)\s+letters\b", re.I),
    re.compile(r"\bno\s+(?:capital|uppercase)\s+letters(?:\s+allowed)?\b", re.I),
    re.compile(r"\bwithout\s+(?:using\s+)?(?:any\s+)?(?:capital|uppercase)\s+letters\b", re.I),
    re.compile(r"\buse\s+all\s+lower\s*case(?:\s+letters)?\b|\bin\s+all\s+lower\s*case\b", re.I),
)
_OPT_RE = re.compile(
    r"\banswer\s+with\s+one\s+of\s+the\s+following\s+options\s*:\s*([^\n]+?)\.\s*"
    r"(?:do\s+not\s+give\s+any\s+explanation|no\s+other\s+text|do\s+not\s+produce\s+any\s+other\s+text)",
    re.I,
)
_WORD_PER_LINE_RE = re.compile(r"\bwrite\s+each\s+word\s+on\s+a\s+new\s+line\b", re.I)
_NO_WS_RE = re.compile(r"\b(?:output|response)\s+(?:should|must)\s+not\s+contain\s+any\s+whitespace\b", re.I)
_POSTSCRIPT_RE = re.compile(
    r"\badd\s+a\s+postscript\s+starting\s+with\s+(QTOKEN_\d+_QEND|P\.S\.|P\.P\.S\.?)",
    re.I,
)

# Sentence splitting & bullet evaluation pre-compiled helpers
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.")
_INITIALS_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}")
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PARA_BLANK_SPLIT_RE = re.compile(r"\n\s*\n+")
_BULLET_STAR_LINE_RE = re.compile(r"^\s*\*\s+\S")
_BULLET_DASH_LINE_RE = re.compile(r"^\s*-\s+\S")
_BULLET_NUM_LINE_RE = re.compile(r"^\s*\d+[.)]\s+\S")
_BULLET_ANY_LINE_RE = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)\S")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n([\s\S]*?)\n```", re.I)


@dataclass(frozen=True, slots=True)
class ConstraintSpec:
    """Single deterministic constraint extracted from a user prompt."""

    kind: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "description": self.description,
            "params": dict(self.params),
        }


@dataclass(frozen=True, slots=True)
class ConstraintCheckResult:
    """Aggregated deterministic check results for one candidate response."""

    constraints_detected: int
    passed_count: int
    failed_count: int
    all_passed: bool
    failures: tuple[str, ...] = ()
    passed: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraints_detected": self.constraints_detected,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "all_passed": self.all_passed,
            "failures": list(self.failures),
            "passed": list(self.passed),
        }


def _parse_count(token: str) -> int | None:
    low = token.strip().lower()
    if low.isdigit():
        return int(low)
    return _FREQ_WORDS.get(low)


def _sanitize_prompt_for_directives(prompt: str) -> tuple[str, dict[str, str]]:
    """Mask fenced code blocks, inline code, and quoted spans to prevent false triggers."""
    if not prompt:
        return "", {}

    placeholders: dict[str, str] = {}
    counter = 0

    def _next_token(value: str) -> str:
        nonlocal counter
        tok = f"QTOKEN_{counter}_QEND"
        placeholders[tok] = value
        counter += 1
        return tok

    masked = prompt
    if "```" in masked or "~~~" in masked:
        masked = _FENCED_CODE_RE.sub("\n __CODE_BLOCK__ \n", masked)
    if "`" in masked:
        masked = _INLINE_CODE_RE.sub(lambda m: f" {_next_token(m.group(1))} ", masked)
    if '"' in masked or "“" in masked:
        masked = _DOUBLE_QUOTE_RE.sub(
            lambda m: f" {_next_token(m.group(1) if m.group(1) is not None else m.group(2))} ",
            masked,
        )
    if "'" in masked or "‘" in masked:
        masked = _SINGLE_QUOTE_RE.sub(
            lambda m: f" {_next_token(m.group(1) if m.group(1) is not None else m.group(2))} ",
            masked,
        )
    if "\xa0" in masked:
        masked = masked.replace("\xa0", " ")
    if "  " in masked or "\t" in masked:
        masked = _HORIZ_WS_RE.sub(" ", masked)
    return masked, placeholders


def _resolve_arg(raw: str, placeholders: dict[str, str]) -> tuple[str, bool]:
    """Return ``(resolved_text, was_quoted)`` for an extracted token or literal."""
    stripped = raw.strip()
    if not placeholders:
        return stripped, False
    m = _QTOKEN_RE.fullmatch(stripped)
    if m:
        return placeholders.get(stripped, ""), True
    if "QTOKEN_" in stripped:
        expanded = _QTOKEN_RE.sub(lambda mm: placeholders.get(mm.group(0), ""), stripped)
        return expanded, True
    return stripped, False


def _extract_word_count_specs(scan: str) -> list[ConstraintSpec]:
    specs: list[ConstraintSpec] = []
    consumed: list[tuple[int, int]] = []

    def _overlaps(span: tuple[int, int]) -> bool:
        return any(s < span[1] and span[0] < e for s, e in consumed)

    for rx in _WC_RANGE_PATS:
        for m in rx.finditer(scan):
            if _overlaps(m.span()):
                continue
            lo = _parse_count(m.group(1))
            hi = _parse_count(m.group(2))
            if lo is not None and hi is not None and 0 <= lo <= hi:
                consumed.append(m.span())
                specs.append(
                    ConstraintSpec(
                        kind="word_count",
                        description=f"word count between {lo} and {hi}",
                        params={"op": "between", "min": lo, "max": hi},
                    )
                )

    for m in _WC_EXACT_RE.finditer(scan):
        if _overlaps(m.span()):
            continue
        n = _parse_count(m.group(1))
        if n is not None:
            consumed.append(m.span())
            specs.append(
                ConstraintSpec(
                    kind="word_count",
                    description=f"exactly {n} words",
                    params={"op": "eq", "value": n},
                )
            )

    for rx in _WC_UPPER_INC_PATS:
        for m in rx.finditer(scan):
            if _overlaps(m.span()):
                continue
            n = _parse_count(m.group(1))
            if n is not None:
                consumed.append(m.span())
                specs.append(
                    ConstraintSpec(
                        kind="word_count",
                        description=f"at most {n} words",
                        params={"op": "le", "value": n},
                    )
                )

    for rx in _WC_LOWER_INC_PATS:
        for m in rx.finditer(scan):
            if _overlaps(m.span()):
                continue
            n = _parse_count(m.group(1))
            if n is not None:
                consumed.append(m.span())
                specs.append(
                    ConstraintSpec(
                        kind="word_count",
                        description=f"at least {n} words",
                        params={"op": "ge", "value": n},
                    )
                )

    for m in _WC_UPPER_LT_RE.finditer(scan):
        if _overlaps(m.span()):
            continue
        n = _parse_count(m.group(1))
        if n is not None:
            consumed.append(m.span())
            specs.append(
                ConstraintSpec(
                    kind="word_count",
                    description=f"fewer than {n} words",
                    params={"op": "lt", "value": n},
                )
            )

    for m in _WC_LOWER_GT_RE.finditer(scan):
        if _overlaps(m.span()):
            continue
        n = _parse_count(m.group(1))
        if n is not None:
            consumed.append(m.span())
            specs.append(
                ConstraintSpec(
                    kind="word_count",
                    description=f"more than {n} words",
                    params={"op": "gt", "value": n},
                )
            )

    return specs


def _extract_unique_and_repeat_word_specs(scan: str, scan_low: str) -> list[ConstraintSpec]:
    specs: list[ConstraintSpec] = []
    if "unique" in scan_low:
        for m in _UNIQUE_WORDS_RE.finditer(scan):
            n = _parse_count(m.group(1))
            if n is not None:
                specs.append(
                    ConstraintSpec(
                        kind="unique_word_count",
                        description=f"at least {n} unique words",
                        params={"op": "ge", "value": n},
                    )
                )

    if "repeat" in scan_low:
        for m in _WORD_REPEAT_RE.finditer(scan):
            n = _parse_count(m.group(1))
            if n is not None:
                specs.append(
                    ConstraintSpec(
                        kind="word_repeat_limit",
                        description=f"no word repeated more than {n} times",
                        params={"max_repeats": n},
                    )
                )
    return specs


def _extract_unit_count_specs(
    scan: str,
    pats: dict[str, Any],
    *,
    kind: str,
    unit_label: str,
    allow_bare_directive: bool = True,
) -> list[ConstraintSpec]:
    specs: list[ConstraintSpec] = []
    consumed: list[tuple[int, int]] = []

    def _overlaps(span: tuple[int, int]) -> bool:
        return any(s < span[1] and span[0] < e for s, e in consumed)

    def _has_per_unit_guard(end_idx: int) -> bool:
        tail = scan[end_idx : end_idx + 80]
        sentence_tail = tail.split(".", 1)[0].split("\n", 1)[0]
        return bool(_PER_UNIT_GUARD_RE.search(sentence_tail))

    for rx in pats["range"]:
        for m in rx.finditer(scan):
            if _overlaps(m.span()):
                continue
            lo = _parse_count(m.group(1))
            hi = _parse_count(m.group(2))
            if lo is not None and hi is not None and 0 <= lo <= hi:
                consumed.append(m.span())
                specs.append(
                    ConstraintSpec(
                        kind=kind,
                        description=f"{unit_label} between {lo} and {hi}",
                        params={"op": "between", "min": lo, "max": hi},
                    )
                )

    for m in pats["eq"].finditer(scan):
        if _overlaps(m.span()) or _has_per_unit_guard(m.end()):
            continue
        n = _parse_count(m.group(1))
        if n is not None:
            consumed.append(m.span())
            specs.append(
                ConstraintSpec(
                    kind=kind,
                    description=f"exactly {n} {unit_label}",
                    params={"op": "eq", "value": n},
                )
            )

    for m in pats["le"].finditer(scan):
        if _overlaps(m.span()):
            continue
        n = _parse_count(m.group(1))
        if n is not None:
            consumed.append(m.span())
            specs.append(
                ConstraintSpec(
                    kind=kind,
                    description=f"at most {n} {unit_label}",
                    params={"op": "le", "value": n},
                )
            )

    for rx in pats["ge"]:
        for m in rx.finditer(scan):
            if _overlaps(m.span()):
                continue
            n = _parse_count(m.group(1))
            if n is not None:
                consumed.append(m.span())
                specs.append(
                    ConstraintSpec(
                        kind=kind,
                        description=f"at least {n} {unit_label}",
                        params={"op": "ge", "value": n},
                    )
                )

    for m in pats["lt"].finditer(scan):
        if _overlaps(m.span()):
            continue
        n = _parse_count(m.group(1))
        if n is not None:
            consumed.append(m.span())
            specs.append(
                ConstraintSpec(
                    kind=kind,
                    description=f"fewer than {n} {unit_label}",
                    params={"op": "lt", "value": n},
                )
            )

    for m in pats["gt"].finditer(scan):
        if _overlaps(m.span()):
            continue
        n = _parse_count(m.group(1))
        if n is not None:
            consumed.append(m.span())
            specs.append(
                ConstraintSpec(
                    kind=kind,
                    description=f"more than {n} {unit_label}",
                    params={"op": "gt", "value": n},
                )
            )

    if allow_bare_directive:
        for m in pats["bare"].finditer(scan):
            if _overlaps(m.span()) or _has_per_unit_guard(m.end()):
                continue
            n = _parse_count(m.group(1))
            if n is not None:
                consumed.append(m.span())
                specs.append(
                    ConstraintSpec(
                        kind=kind,
                        description=f"exactly {n} {unit_label}",
                        params={"op": "eq", "value": n},
                    )
                )

    return specs


def _extract_paragraph_specs(scan: str, scan_low: str, placeholders: dict[str, str]) -> list[ConstraintSpec]:
    specs = (
        _extract_unit_count_specs(
            scan,
            _PARAGRAPH_UNIT_PATS,
            kind="paragraph_count",
            unit_label="paragraphs",
            allow_bare_directive=True,
        )
        if "paragraph" in scan_low
        else []
    )

    sep = "blank_line"
    has_explicit_divider = False
    if "separat" in scan_low or "divider" in scan_low:
        sep_match = _PARA_SEP_RE.search(scan)
        if sep_match:
            tok = sep_match.group(1)
            resolved, _ = _resolve_arg(tok, placeholders)
            low = resolved.strip().lower()
            if resolved.strip() in {"***", "---", "==="}:
                sep = resolved.strip()
                has_explicit_divider = True
            elif "new" in low and ("two" in low or "double" in low):
                sep = "blank_line"
            elif "blank" in low:
                sep = "blank_line"
            elif "newline" in low or "new line" in low:
                sep = "newline"
        elif _PARA_DIVIDER_RE.search(scan):
            sep = "***"
            has_explicit_divider = True

    if not specs and has_explicit_divider and "section" in scan_low:
        specs = _extract_unit_count_specs(
            scan,
            _SECTION_UNIT_PATS,
            kind="paragraph_count",
            unit_label="sections",
            allow_bare_directive=True,
        )

    if not specs:
        return specs

    updated: list[ConstraintSpec] = []
    for sp in specs:
        params = dict(sp.params)
        params["separator"] = sep
        updated.append(ConstraintSpec(kind=sp.kind, description=f"{sp.description} (sep={sep})", params=params))
    return updated


def _extract_bullet_specs(scan: str, scan_low: str, placeholders: dict[str, str]) -> list[ConstraintSpec]:
    specs: list[ConstraintSpec] = []
    if "bullet" in scan_low:
        specs = _extract_unit_count_specs(
            scan,
            _BULLET_UNIT_PATS_A,
            kind="bullet_count",
            unit_label="bullet points",
            allow_bare_directive=True,
        )
    if not specs and "numbered" in scan_low:
        specs = _extract_unit_count_specs(
            scan,
            _BULLET_UNIT_PATS_B,
            kind="bullet_count",
            unit_label="bullet points",
            allow_bare_directive=True,
        )
    if not specs:
        return specs

    marker: str | None = None
    if _BULLET_STAR_RE.search(scan):
        m_q = _BULLET_STAR_Q_RE.search(scan)
        if m_q:
            arg, _ = _resolve_arg(m_q.group(1), placeholders)
            if arg.strip().startswith("*"):
                marker = "*"
            elif arg.strip().startswith("-"):
                marker = "-"
        else:
            marker = "*"
    elif _BULLET_DASH_RE.search(scan):
        marker = "-"
    elif _BULLET_NUMBERED_RE.search(scan):
        marker = "numbered"

    updated: list[ConstraintSpec] = []
    for sp in specs:
        params = dict(sp.params)
        if marker is not None:
            params["marker"] = marker
        updated.append(ConstraintSpec(kind=sp.kind, description=sp.description, params=params))
    return updated


def _extract_json_specs(scan: str) -> list[ConstraintSpec]:
    if not any(rx.search(scan) for rx in _JSON_DIRECTIVE_PATS):
        return []

    strict_no_fences = bool(_JSON_NO_FENCES_RE.search(scan))
    expected_type: str | None = None
    if _JSON_OBJ_RE.search(scan):
        expected_type = "object"
    elif _JSON_ARR_RE.search(scan):
        expected_type = "array"

    desc = "valid JSON (no markdown fences)" if strict_no_fences else "valid JSON"
    if expected_type is not None:
        desc = f"{desc} ({expected_type})"
    return [
        ConstraintSpec(
            kind="json_format",
            description=desc,
            params={"allow_fences": not strict_no_fences, "expected_type": expected_type},
        )
    ]


def _split_keyword_args(raw_list: str, placeholders: dict[str, str]) -> list[str]:
    """Split a comma/conjunction-separated list of quoted or unquoted keywords."""
    if placeholders and "QTOKEN_" in raw_list:
        qtokens = list(_QTOKEN_RE.finditer(raw_list))
        if qtokens:
            out: list[str] = []
            for m in qtokens:
                val, _ = _resolve_arg(m.group(0), placeholders)
                if val:
                    out.append(val)
            return out

    parts = _KW_SPLIT_RE.split(raw_list.strip())
    out = []
    for p in parts:
        cleaned = p.strip().strip(".,;:!?")
        if not cleaned or cleaned.lower() in _SKIP_UNQUOTED_WORDS:
            continue
        if len(cleaned) > 60:
            continue
        out.append(cleaned)
    return out


def _extract_keyword_and_char_specs(scan: str, scan_low: str, placeholders: dict[str, str]) -> list[ConstraintSpec]:
    specs: list[ConstraintSpec] = []
    consumed_spans: list[tuple[int, int]] = []

    def _overlaps(span: tuple[int, int]) -> bool:
        return any(s < span[1] and span[0] < e for s, e in consumed_spans)

    has_kw_cue = any(w in scan_low for w in ("keyword", "word", "phrase", "include", "contain", "mention"))
    has_neg_cue = any(w in scan_low for w in ("not", "n't", "never", "avoid", "without"))

    if has_kw_cue and ("time" in scan_low or "once" in scan_low or "twice" in scan_low or "thrice" in scan_low or "appear" in scan_low):
        for rx in _KW_FREQ_PATS:
            for m in rx.finditer(scan):
                kw, was_q = _resolve_arg(m.group(1), placeholders)
                if not kw or (not was_q and kw.lower() in _SKIP_UNQUOTED_WORDS):
                    continue
                consumed_spans.append(m.span())
                rel_raw = m.group(2)
                cnt_raw = m.group(3)
                word_freq = m.group(4)
                bare_cnt = m.group(5)
                if word_freq:
                    cnt = _parse_count(word_freq)
                    op = "ge"
                elif bare_cnt:
                    cnt = _parse_count(bare_cnt)
                    op = "ge" if "or more" in m.group(0).lower() else "eq"
                else:
                    cnt = _parse_count(cnt_raw or "")
                    rel_low = (rel_raw or "").lower()
                    if "at least" in rel_low:
                        op = "ge"
                    elif "at most" in rel_low:
                        op = "le"
                    elif "less" in rel_low or "fewer" in rel_low:
                        op = "lt"
                    elif "more" in rel_low or "greater" in rel_low:
                        op = "gt"
                    else:
                        op = "eq"
                if cnt is not None:
                    specs.append(
                        ConstraintSpec(
                            kind="keyword_frequency",
                            description=f"keyword {kw!r} {op} {cnt} times",
                            params={"keyword": kw, "op": op, "count": cnt},
                        )
                    )

    if "letter" in scan_low and "appear" in scan_low:
        for m in _LETTER_FREQ_RE.finditer(scan):
            ch_raw, _ = _resolve_arg(m.group(1), placeholders)
            ch = ch_raw.strip()
            if len(ch) == 1 and ch.isalpha():
                consumed_spans.append(m.span())
                rel_low = m.group(2).lower()
                cnt = _parse_count(m.group(3))
                if cnt is not None:
                    if "at least" in rel_low:
                        op = "ge"
                    elif "at most" in rel_low:
                        op = "le"
                    elif "less" in rel_low or "fewer" in rel_low:
                        op = "lt"
                    elif "more" in rel_low or "greater" in rel_low:
                        op = "gt"
                    else:
                        op = "eq"
                    specs.append(
                        ConstraintSpec(
                            kind="letter_frequency",
                            description=f"letter {ch!r} {op} {cnt} times",
                            params={"letter": ch, "op": op, "count": cnt},
                        )
                    )

    if has_neg_cue:
        for rx in _FORB_KW_PATS:
            for m in rx.finditer(scan):
                consumed_spans.append(m.span())
                items = _split_keyword_args(m.group(1), placeholders)
                if items:
                    specs.append(
                        ConstraintSpec(
                            kind="forbidden_keywords",
                            description=f"forbid keywords: {', '.join(items)}",
                            params={"keywords": tuple(items)},
                        )
                    )

        if "letter" in scan_low or "character" in scan_low or "symbol" in scan_low:
            for m in _FORB_CHAR_RE.finditer(scan):
                consumed_spans.append(m.span())
                ch_raw, _ = _resolve_arg(m.group(1), placeholders)
                ch = ch_raw.strip()
                if len(ch) == 1:
                    specs.append(
                        ConstraintSpec(
                            kind="forbidden_chars",
                            description=f"forbid character {ch!r}",
                            params={"chars": (ch,), "case_insensitive": ch.isalpha()},
                        )
                    )

    if "comma" in scan_low and _NO_COMMA_RE.search(scan):
        specs.append(
            ConstraintSpec(
                kind="forbidden_chars",
                description="no commas allowed",
                params={"chars": (",",), "case_insensitive": False},
            )
        )

    if has_kw_cue:
        for rx in _REQ_KW_PATS:
            for m in rx.finditer(scan):
                if _overlaps(m.span()):
                    continue
                prefix = scan[max(0, m.start() - 20) : m.start()].lower()
                if _NEG_PREFIX_RE.search(prefix):
                    continue
                items = _split_keyword_args(m.group(1), placeholders)
                if items:
                    consumed_spans.append(m.span())
                    specs.append(
                        ConstraintSpec(
                            kind="required_keywords",
                            description=f"require keywords: {', '.join(items)}",
                            params={"keywords": tuple(items)},
                        )
                    )

    return specs


def _extract_start_end_case_format_specs(scan: str, scan_low: str, placeholders: dict[str, str]) -> list[ConstraintSpec]:
    specs: list[ConstraintSpec] = []

    if "start" in scan_low or "begin" in scan_low:
        for m in _START_Q_RE.finditer(scan):
            phrase, _ = _resolve_arg(m.group(1), placeholders)
            if phrase and phrase.lower() not in _NON_LITERAL_POS_PHRASES:
                specs.append(
                    ConstraintSpec(
                        kind="start_phrase",
                        description=f"start with {phrase!r}",
                        params={"phrase": phrase},
                    )
                )
        if not any(s.kind == "start_phrase" for s in specs):
            m_unq = _START_UNQ_RE.search(scan)
            if m_unq:
                phrase, _ = _resolve_arg(m_unq.group(1), placeholders)
                phrase = phrase.strip().rstrip(".")
                if phrase and phrase.lower() not in _NON_LITERAL_POS_PHRASES:
                    specs.append(
                        ConstraintSpec(
                            kind="start_phrase",
                            description=f"start with {phrase!r}",
                            params={"phrase": phrase},
                        )
                    )

    if "end" in scan_low or "finish" in scan_low or "conclude" in scan_low or "last" in scan_low:
        for m in _END_Q_RE.finditer(scan):
            phrase, _ = _resolve_arg(m.group(1), placeholders)
            if phrase and phrase.lower() not in _NON_LITERAL_POS_PHRASES:
                specs.append(
                    ConstraintSpec(
                        kind="end_phrase",
                        description=f"end with {phrase!r}",
                        params={"phrase": phrase},
                    )
                )
        if not any(s.kind == "end_phrase" for s in specs):
            m_last = _END_LAST_RE.search(scan)
            if m_last:
                phrase, _ = _resolve_arg(m_last.group(1), placeholders)
                if phrase:
                    specs.append(
                        ConstraintSpec(
                            kind="end_phrase",
                            description=f"end with {phrase!r}",
                            params={"phrase": phrase},
                        )
                    )
        if not any(s.kind == "end_phrase" for s in specs):
            m_unq = _END_UNQ_RE.search(scan)
            if m_unq:
                phrase, _ = _resolve_arg(m_unq.group(1), placeholders)
                phrase = phrase.strip()
                if phrase and phrase.lower() not in _NON_LITERAL_POS_PHRASES:
                    specs.append(
                        ConstraintSpec(
                            kind="end_phrase",
                            description=f"end with {phrase!r}",
                            params={"phrase": phrase},
                        )
                    )

    if "quot" in scan_low and _QUOT_WRAP_RE.search(scan):
        specs.append(
            ConstraintSpec(
                kind="quotation_wrap",
                description="wrap entire response in double quotes",
                params={},
            )
        )

    if "upper" in scan_low or "capital" in scan_low or "caps" in scan_low or "lowercase" in scan_low:
        if any(rx.search(scan) for rx in _UPPER_PATS):
            specs.append(
                ConstraintSpec(
                    kind="all_uppercase",
                    description="all uppercase letters (no lowercase)",
                    params={},
                )
            )

    if "lower" in scan_low or "capital" in scan_low or "upper" in scan_low:
        if any(rx.search(scan) for rx in _LOWER_PATS):
            specs.append(
                ConstraintSpec(
                    kind="all_lowercase",
                    description="all lowercase letters (no uppercase)",
                    params={},
                )
            )

    if "option" in scan_low:
        m_opt = _OPT_RE.search(scan)
        if m_opt:
            raw_opts = m_opt.group(1).strip()
            if "/" in raw_opts and "," not in raw_opts:
                opts = tuple(o.strip() for o in raw_opts.split("/") if o.strip())
            else:
                opts = tuple(o.strip() for o in raw_opts.split(",") if o.strip())
            if len(opts) >= 2:
                specs.append(
                    ConstraintSpec(
                        kind="response_options",
                        description=f"exact option in {opts!r}",
                        params={"options": opts},
                    )
                )

    if ("new line" in scan_low or "newline" in scan_low) and _WORD_PER_LINE_RE.search(scan):
        specs.append(
            ConstraintSpec(
                kind="word_per_line",
                description="write each word on a new line",
                params={},
            )
        )

    if "whitespace" in scan_low and _NO_WS_RE.search(scan):
        specs.append(
            ConstraintSpec(
                kind="no_whitespace",
                description="no whitespace allowed",
                params={},
            )
        )

    if "postscript" in scan_low:
        m_ps = _POSTSCRIPT_RE.search(scan)
        if m_ps:
            marker, _ = _resolve_arg(m_ps.group(1), placeholders)
            if marker:
                specs.append(
                    ConstraintSpec(
                        kind="postscript",
                        description=f"postscript starting with {marker!r}",
                        params={"marker": marker},
                    )
                )

    return specs


def _dedupe_specs(specs: list[ConstraintSpec]) -> tuple[ConstraintSpec, ...]:
    if len(specs) <= 1:
        return tuple(specs)
    seen: set[tuple[str, tuple[tuple[str, Any], ...]]] = set()
    out: list[ConstraintSpec] = []
    for sp in specs:
        key = (sp.kind, tuple(sorted(sp.params.items())))
        if key not in seen:
            seen.add(key)
            out.append(sp)
    return tuple(out)


def extract_constraints(prompt: str) -> tuple[ConstraintSpec, ...]:
    """Parse deterministic verifiable instruction constraints from a user prompt."""
    if not isinstance(prompt, str) or not prompt.strip():
        return ()

    scan, placeholders = _sanitize_prompt_for_directives(prompt)
    scan_low = scan.lower()
    specs: list[ConstraintSpec] = []
    if "word" in scan_low:
        specs.extend(_extract_word_count_specs(scan))
        specs.extend(_extract_unique_and_repeat_word_specs(scan, scan_low))
    if "sentence" in scan_low:
        specs.extend(
            _extract_unit_count_specs(
                scan,
                _SENTENCE_UNIT_PATS,
                kind="sentence_count",
                unit_label="sentences",
                allow_bare_directive=True,
            )
        )
    if "paragraph" in scan_low or "section" in scan_low:
        specs.extend(_extract_paragraph_specs(scan, scan_low, placeholders))
    if "bullet" in scan_low or "numbered" in scan_low:
        specs.extend(_extract_bullet_specs(scan, scan_low, placeholders))
    if "json" in scan_low:
        specs.extend(_extract_json_specs(scan))
    specs.extend(_extract_keyword_and_char_specs(scan, scan_low, placeholders))
    specs.extend(_extract_start_end_case_format_specs(scan, scan_low, placeholders))
    return _dedupe_specs(specs)


def _check_numeric_bound(observed: int, params: dict[str, Any]) -> bool:
    op = params["op"]
    if op == "between":
        return int(params["min"]) <= observed <= int(params["max"])
    val = int(params["value"])
    if op == "eq":
        return observed == val
    if op == "ge":
        return observed >= val
    if op == "le":
        return observed <= val
    if op == "lt":
        return observed < val
    if op == "gt":
        return observed > val
    raise ValueError(f"Unknown bound op: {op!r}")


def _split_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\x00"), cleaned)
    protected = _INITIALS_RE.sub(lambda m: m.group(0).replace(".", "\x00"), protected)
    protected = _DECIMAL_DOT_RE.sub("\x00", protected)
    protected = protected.replace("...", "\x00\x00\x00")
    parts = _SENT_SPLIT_RE.split(protected)
    return [p for p in parts if _WORD_RE.search(p)]


def _split_paragraphs(text: str, separator: str) -> tuple[list[str], bool]:
    stripped = text.strip()
    if not stripped:
        return [], True
    if separator in {"***", "---", "==="}:
        raw_parts = [p.strip() for p in text.split(separator)]
        has_empty_edge = any(not p for p in raw_parts)
        return [p for p in raw_parts if p], not has_empty_edge
    if separator == "newline":
        parts = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        return parts, True
    parts = [p.strip() for p in _PARA_BLANK_SPLIT_RE.split(stripped) if p.strip()]
    return parts, True


def _count_bullets(text: str, marker: str | None) -> int:
    lines = text.splitlines()
    if marker == "*":
        return sum(1 for ln in lines if _BULLET_STAR_LINE_RE.match(ln))
    if marker == "-":
        return sum(1 for ln in lines if _BULLET_DASH_LINE_RE.match(ln))
    if marker == "numbered":
        return sum(1 for ln in lines if _BULLET_NUM_LINE_RE.match(ln))
    return sum(1 for ln in lines if _BULLET_ANY_LINE_RE.match(ln))


@lru_cache(maxsize=512)
def _keyword_regex(kw: str) -> re.Pattern[str]:
    esc = re.escape(kw)
    prefix = r"(?<!\w)" if kw and (kw[0].isalnum() or kw[0] == "_") else ""
    suffix = r"(?!\w)" if kw and (kw[-1].isalnum() or kw[-1] == "_") else ""
    return re.compile(f"{prefix}{esc}{suffix}", re.IGNORECASE)


def _strip_outer_quotes_if_needed(text: str, strip_quotes: bool) -> str:
    s = text.strip()
    if strip_quotes and len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].strip()
    return s


def _evaluate_spec(spec: ConstraintSpec, candidate: str, *, quotation_wrapped: bool) -> tuple[bool, str]:
    kind = spec.kind
    params = spec.params

    if kind == "word_count":
        n_words = len(_WORD_RE.findall(candidate))
        ok = _check_numeric_bound(n_words, params)
        return ok, f"{spec.description} (observed={n_words})"

    if kind == "unique_word_count":
        uniq = len({w.lower() for w in _WORD_RE.findall(candidate)})
        ok = _check_numeric_bound(uniq, params)
        return ok, f"{spec.description} (observed={uniq})"

    if kind == "word_repeat_limit":
        words = [w.lower() for w in _WORD_RE.findall(candidate)]
        max_rep = max(Counter(words).values(), default=0)
        limit = int(params["max_repeats"])
        return max_rep <= limit, f"{spec.description} (observed_max={max_rep})"

    if kind == "sentence_count":
        n_sent = len(_split_sentences(candidate))
        ok = _check_numeric_bound(n_sent, params)
        return ok, f"{spec.description} (observed={n_sent})"

    if kind == "paragraph_count":
        parts, clean_sep = _split_paragraphs(candidate, str(params.get("separator", "blank_line")))
        n_para = len(parts)
        ok = clean_sep and _check_numeric_bound(n_para, params)
        return ok, f"{spec.description} (observed={n_para})"

    if kind == "bullet_count":
        n_bul = _count_bullets(candidate, params.get("marker"))
        ok = _check_numeric_bound(n_bul, params)
        return ok, f"{spec.description} (observed={n_bul})"

    if kind == "json_format":
        s = candidate.strip()
        if not s:
            return False, f"{spec.description} (empty response)"
        allow_fences = bool(params.get("allow_fences", True))
        parsed_obj: Any = None
        parsed_ok = False
        if not allow_fences and "```" in s:
            return False, f"{spec.description} (contains markdown fences)"
        try:
            parsed_obj = json.loads(s)
            parsed_ok = True
        except json.JSONDecodeError:
            if allow_fences:
                m_fence = _JSON_FENCE_RE.fullmatch(s)
                if m_fence:
                    try:
                        parsed_obj = json.loads(m_fence.group(1).strip())
                        parsed_ok = True
                    except json.JSONDecodeError:
                        parsed_ok = False
        if not parsed_ok:
            return False, f"{spec.description} (invalid JSON)"
        expected_type = params.get("expected_type")
        if expected_type == "object" and not isinstance(parsed_obj, dict):
            return False, f"{spec.description} (expected JSON object)"
        if expected_type == "array" and not isinstance(parsed_obj, list):
            return False, f"{spec.description} (expected JSON array)"
        return True, spec.description

    if kind == "required_keywords":
        missing = [kw for kw in params["keywords"] if not _keyword_regex(kw).search(candidate)]
        if missing:
            return False, f"{spec.description} (missing={missing!r})"
        return True, spec.description

    if kind == "keyword_frequency":
        kw = str(params["keyword"])
        hits = len(_keyword_regex(kw).findall(candidate))
        ok = _check_numeric_bound(hits, {"op": params["op"], "value": params["count"]})
        return ok, f"{spec.description} (observed={hits})"

    if kind == "letter_frequency":
        ch = str(params["letter"]).lower()
        hits = candidate.lower().count(ch)
        ok = _check_numeric_bound(hits, {"op": params["op"], "value": params["count"]})
        return ok, f"{spec.description} (observed={hits})"

    if kind == "forbidden_keywords":
        present = [kw for kw in params["keywords"] if _keyword_regex(kw).search(candidate)]
        if present:
            return False, f"{spec.description} (found={present!r})"
        return True, spec.description

    if kind == "forbidden_chars":
        ci = bool(params.get("case_insensitive", False))
        haystack = candidate.lower() if ci else candidate
        found = [ch for ch in params["chars"] if (ch.lower() if ci else ch) in haystack]
        if found:
            return False, f"{spec.description} (found={found!r})"
        return True, spec.description

    if kind == "start_phrase":
        phrase = str(params["phrase"])
        body = _strip_outer_quotes_if_needed(candidate, quotation_wrapped)
        ok = body.lstrip().startswith(phrase)
        return ok, spec.description

    if kind == "end_phrase":
        phrase = str(params["phrase"])
        body = _strip_outer_quotes_if_needed(candidate, quotation_wrapped)
        ok = body.rstrip().endswith(phrase) or candidate.rstrip().endswith(phrase)
        return ok, spec.description

    if kind == "quotation_wrap":
        s = candidate.strip()
        ok = len(s) >= 2 and s[0] == '"' and s[-1] == '"'
        return ok, spec.description

    if kind == "all_uppercase":
        has_alpha = any(ch.isalpha() for ch in candidate)
        has_lower = any(ch.islower() for ch in candidate)
        ok = has_alpha and not has_lower
        return ok, spec.description

    if kind == "all_lowercase":
        has_alpha = any(ch.isalpha() for ch in candidate)
        has_upper = any(ch.isupper() for ch in candidate)
        ok = has_alpha and not has_upper
        return ok, spec.description

    if kind == "response_options":
        ok = candidate.strip() in params["options"]
        return ok, spec.description

    if kind == "word_per_line":
        lines = [ln.strip() for ln in candidate.splitlines() if ln.strip()]
        ok = bool(lines) and all(len(ln.split()) == 1 for ln in lines)
        return ok, spec.description

    if kind == "no_whitespace":
        ok = bool(candidate) and not any(ch.isspace() for ch in candidate)
        return ok, spec.description

    if kind == "postscript":
        marker = str(params["marker"])
        ok = bool(re.search(rf"(?m)(?:^|\n)\s*{re.escape(marker)}", candidate, re.I))
        return ok, spec.description

    raise ValueError(f"Unsupported constraint kind: {kind!r}")


def _evaluate_specs(specs: tuple[ConstraintSpec, ...], candidate: str) -> ConstraintCheckResult:
    if not specs:
        return ConstraintCheckResult(
            constraints_detected=0,
            passed_count=0,
            failed_count=0,
            all_passed=True,
            failures=(),
            passed=(),
        )

    quotation_wrapped = any(s.kind == "quotation_wrap" for s in specs)
    passed: list[str] = []
    failures: list[str] = []
    for sp in specs:
        ok, msg = _evaluate_spec(sp, candidate, quotation_wrapped=quotation_wrapped)
        if ok:
            passed.append(msg)
        else:
            failures.append(msg)

    return ConstraintCheckResult(
        constraints_detected=len(specs),
        passed_count=len(passed),
        failed_count=len(failures),
        all_passed=len(failures) == 0,
        failures=tuple(failures),
        passed=tuple(passed),
    )


def check_candidate_constraints(prompt: str, candidate: str) -> ConstraintCheckResult:
    """Extract constraints from ``prompt`` and deterministically verify ``candidate``."""
    specs = extract_constraints(prompt)
    return _evaluate_specs(specs, candidate)


def filter_or_rank_candidates(
    prompt: str,
    candidates: Sequence[str],
    base_scores: Sequence[float] | None = None,
    penalty: float = 1e6,
) -> dict[str, Any]:
    """Re-rank or filter candidates by deterministic constraint satisfaction.

    Acts as a pure identity pass-through (``all_passed=True``, untouched scores
    and order) whenever zero constraints are detected in ``prompt``.
    """
    if isinstance(candidates, str):
        raise TypeError("candidates must be a sequence of candidate strings, not a bare str.")
    cand_list = list(candidates)
    n_cands = len(cand_list)

    pen = float(penalty)
    if not math.isfinite(pen) or pen < 0.0:
        raise ValueError(f"penalty must be finite and >= 0, got {penalty!r}")

    if base_scores is not None:
        if len(base_scores) != n_cands:
            raise ValueError(f"base_scores length ({len(base_scores)}) != candidates length ({n_cands})")
        scores_in = tuple(float(s) for s in base_scores)
        if not all(math.isfinite(s) for s in scores_in):
            raise ValueError("base_scores must all be finite floats")
    else:
        scores_in = tuple(0.0 for _ in range(n_cands))

    specs = extract_constraints(prompt)
    if not specs:
        ranked = (
            tuple(sorted(range(n_cands), key=lambda i: (-scores_in[i], i)))
            if base_scores is not None
            else tuple(range(n_cands))
        )
        results = tuple(
            ConstraintCheckResult(
                constraints_detected=0,
                passed_count=0,
                failed_count=0,
                all_passed=True,
                failures=(),
                passed=(),
            )
            for _ in range(n_cands)
        )
        return {
            "constraints_detected": 0,
            "constraints": (),
            "all_passed": True,
            "winner_passed": True,
            "passthrough": True,
            "best_idx": ranked[0] if ranked else None,
            "ranked_indices": ranked,
            "base_scores": scores_in,
            "adjusted_scores": scores_in,
            "passing_indices": tuple(range(n_cands)),
            "failing_indices": (),
            "results": results,
        }

    results = tuple(_evaluate_specs(specs, cand) for cand in cand_list)
    adjusted = tuple(scores_in[i] - pen * float(res.failed_count) for i, res in enumerate(results))
    ranked = tuple(sorted(range(n_cands), key=lambda i: (-adjusted[i], i)))
    passing = tuple(i for i, res in enumerate(results) if res.all_passed)
    failing = tuple(i for i, res in enumerate(results) if not res.all_passed)
    best_idx = ranked[0] if ranked else None

    return {
        "constraints_detected": len(specs),
        "constraints": specs,
        "all_passed": all(res.all_passed for res in results),
        "winner_passed": results[best_idx].all_passed if best_idx is not None else True,
        "passthrough": False,
        "best_idx": best_idx,
        "ranked_indices": ranked,
        "base_scores": scores_in,
        "adjusted_scores": adjusted,
        "passing_indices": passing,
        "failing_indices": failing,
        "results": results,
    }
