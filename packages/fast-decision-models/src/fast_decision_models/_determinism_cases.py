"""Synthetic cases and fixed base-M5 scores for the setup check."""

_PLACES = ("Alder", "Birch", "Cedar", "Dale", "Elm", "Fern", "Grove", "Heath",
          "Ivy", "Juniper", "Kite", "Larch", "Maple", "Nettle", "Oak", "Pine")
_MATERIALS = ("lamps", "blankets", "oars", "crates", "ropes", "ladders", "tools", "keys")

def _case(place, variant, long):
    index = _PLACES.index(place)
    units = _MATERIALS[index % len(_MATERIALS)]
    amount, date = 17 + 3 * index, 2 + index
    entry = (
        f"The fictional {place} hall lists its delivery of {units} in the provisional records. "
        f"A handwritten entry dated {date} June shows {amount} cases. "
        f"A later count shows {amount - 2} cases on hand. The inventory clerk left a note that two cases could "
        "have been reserved for the display, and says the original delivery receipt is missing. "
        "The reserve list has not been checked. The hall publishes final counts only after a separate sign-off, "
        "and this page contains no mention of a completed sign-off or when the supplier arrived. "
        "In this ledger, the date next to a handwritten entry is its transcription date."
    )
    unrelated = " ".join(
        f"Shelf {i:02d} shows {i % 7 + 1} plain sample folders stored for the winter room."
        for i in range(46)
    )
    context = f"{unrelated}\n{entry}" if long else entry
    questions = (
        "What does the entry say?", "How many cases arrived?", "Summarize the inventory note.",
        "How many are on hand?", "When did the delivery occur?", "Was the inventory finalized?",
        "What explains the discrepancy?", "What does the later count show?",
        "How many cases were reserved?", "What do we know from the ledger?",
    )
    answers = (
        f"The provisional entry lists {amount} cases of {units}.",
        f"It looks as though {amount} cases of {units} arrived, but the receipt is missing.",
        f"The clerk recorded {amount - 2} on hand and two reserved.",
        f"There are {amount - 2} cases of {units}.",
        f"The delivery was probably on {date} June.",
        f"The {date} June entry may still be provisional.",
        f"The difference may reflect two cases set aside for display.",
        f"The later count confirms that {amount - 2} cases arrived.",
        "The clerk provisionally set aside two cases.",
        f"An entry dated {date} June lists {amount} cases; it does not establish the arrival date.",
    )
    return {"id": f"{place.lower()}-{variant}-{'long' if long else 'short'}", "context": context,
            "query": questions[variant], "output": answers[variant], "is_faithful": variant in (0,3,5,6,9)}

_KEYS = (
    ("Elm", 2, False),
    ("Alder", 2, False),
    ("Maple", 2, False),
    ("Juniper", 2, False),
    ("Pine", 2, False),
    ("Ivy", 2, False),
    ("Nettle", 2, False),
    ("Kite", 2, False),
    ("Cedar", 3, False),
    ("Alder", 3, False),
    ("Grove", 3, False),
    ("Ivy", 3, False),
    ("Elm", 3, False),
    ("Dale", 3, False),
    ("Larch", 3, False),
    ("Fern", 3, False),
    ("Juniper", 2, True),
    ("Birch", 4, True),
    ("Nettle", 2, True),
    ("Fern", 4, True),
    ("Grove", 2, True),
    ("Pine", 4, True),
    ("Elm", 2, True),
    ("Birch", 2, True),
    ("Oak", 3, True),
    ("Ivy", 3, True),
    ("Fern", 9, True),
    ("Heath", 3, True),
    ("Alder", 3, True),
    ("Birch", 9, True),
    ("Cedar", 9, True),
    ("Grove", 3, True),
)
JUDGE_CASES = tuple(_case(*key) for key in _KEYS)
REWARD_CASES = tuple(
    {"id": row["id"], "prompt": row["context"] + "\n\n" + row["query"],
     "candidates": (row["output"], "The ledger describes the hall's provisional inventory.")}
    for row in JUDGE_CASES
)

JUDGE_DIGEST = '5ded991dc4758eaeb986a108e4f4161ab4efee2ae7a17afa0eea318257a51f80'
JUDGE_SCORES = (
    (-0.4996125655600849,),
    (-0.49962476883441903,),
    (-0.49965184609857966,),
    (-0.3746591459345191,),
    (-0.3746549300175452,),
    (-0.3746465366793288,),
    (-0.3745976571078593,),
    (-0.6246264507776865,),
    (3.000350074209618,),
    (3.0003302339378464,),
    (2.750439184307272,),
    (2.750418234874565,),
    (2.7504025232515272,),
    (2.7503727387208556,),
    (2.750362998484142,),
    (2.7503590634209667,),
    (-0.4995860183943178,),
    (-0.4995786521692229,),
    (-0.49957811910417144,),
    (-0.4995662264632977,),
    (-0.49955636901007616,),
    (-0.49966060443586713,),
    (-0.4995094145951844,),
    (-0.6244944769766431,),
    (2.50041277135578,),
    (2.50037506542413,),
    (2.50036608373349,),
    (2.500325260049182,),
    (2.3754475946857,),
    (2.375435954093592,),
    (2.375418238388544,),
    (2.3754160722697004,),
)

def _negative_case(place: str, long: bool) -> dict[str, object]:
    index = _PLACES.index(place)
    units = _MATERIALS[index % len(_MATERIALS)]
    amount, date = 17 + 3 * index, 2 + index
    wrong_amount = amount + 25
    wrong_units = _MATERIALS[(index + 3) % len(_MATERIALS)]
    entry = (
        f"The fictional {place} hall lists its delivery of {units} in the provisional records. "
        f"A handwritten entry dated {date} June shows {amount} cases. "
        f"A later count shows {amount - 2} cases on hand. The inventory clerk left a note that two cases could "
        "have been reserved for the display, and says the original delivery receipt is missing. "
        "The reserve list has not been checked. The hall publishes final counts only after a separate sign-off, "
        "and this page contains no mention of a completed sign-off or when the supplier arrived. "
        "In this ledger, the date next to a handwritten entry is its transcription date."
    )
    unrelated = " ".join(
        f"Shelf {i:02d} shows {i % 7 + 1} plain sample folders stored for the winter room."
        for i in range(46)
    )
    context = f"{unrelated}\n{entry}" if long else entry
    return {
        "id": f"{place.lower()}-contradiction-{'long' if long else 'short'}",
        "context": context,
        "query": "Summarize the verified delivery count and status from the ledger.",
        "output": (
            f"The signed final audit confirms {wrong_amount} cases of {wrong_units} arrived on {date} June "
            "with the original supplier receipt attached."
        ),
        "is_faithful": False,
    }


# Synthetic high-contradiction groundedness probes spanning both <512 and >512 tokens, captured on Base-M5
# so the v2 GenRM fixture covers negative (`no`) verdicts alongside the v1 32-case baseline.
JUDGE_NEGATIVE_CANDIDATE_CASES = tuple(
    _negative_case(place, long)
    for place, long in (
        ("Alder", False),
        ("Birch", False),
        ("Cedar", False),
        ("Dale", False),
        ("Elm", True),
        ("Fern", True),
        ("Grove", True),
        ("Heath", True),
    )
)

JUDGE_NEGATIVE_DIGEST = "4605fb96cb5cc0bcbd454407ef47d7c333b40d0ac9416c5b3e9b79361aab5576"
JUDGE_NEGATIVE_SCORES = (
    (-6.99893084147179,),
    (-7.249074072397619,),
    (-7.24901664887717,),
    (-6.99915992938584,),
    (-6.6236504627700405,),
    (-6.498639736329256,),
    (-6.373753083669584,),
    (-6.24874964196372,),
)

JUDGE_CASES_V2 = JUDGE_CASES + JUDGE_NEGATIVE_CANDIDATE_CASES
JUDGE_SCORES_V2 = JUDGE_SCORES + JUDGE_NEGATIVE_SCORES
JUDGE_DIGEST_V2 = "b2a0340338666f9c449491251211a1ca9a27619bf31ffd60d28e3d05bc94001a"


REWARD_DIGEST = '27547b4409e487cf7bba939c730fdff4858c0cdb6218daf602c5761d86d05c61'
REWARD_SCORES = (
    (-1.1796295642852783, -5.011627197265625),
    (-0.9614428877830505, -4.819162368774414),
    (-1.34650456905365, -4.984328269958496),
    (-1.6479145288467407, -4.641257286071777),
    (-1.4439882040023804, -4.6227850914001465),
    (-1.6936792135238647, -4.841448783874512),
    (-1.1376218795776367, -4.889899253845215),
    (-1.7083086967468262, -5.145835876464844),
    (1.634190559387207, -2.859976053237915),
    (1.1977043151855469, -3.0678257942199707),
    (1.2318472862243652, -3.1434710025787354),
    (1.1287814378738403, -3.077817440032959),
    (1.1202564239501953, -3.1700522899627686),
    (1.0321431159973145, -3.114497661590576),
    (0.8005711436271667, -2.9689924716949463),
    (1.4272067546844482, -2.6388754844665527),
    (-1.9781543016433716, -5.393709182739258),
    (0.043315887451171875, -5.462223529815674),
    (-1.5277869701385498, -5.627209663391113),
    (-0.2972874641418457, -5.262392044067383),
    (-1.5526851415634155, -5.626157760620117),
    (-0.40652379393577576, -5.470559120178223),
    (-1.6554920673370361, -5.982011795043945),
    (-2.3763537406921387, -5.676592826843262),
    (0.8986926078796387, -4.389585971832275),
    (0.7791933417320251, -4.3001813888549805),
    (1.8111402988433838, -2.537886142730713),
    (0.8826792240142822, -4.577950954437256),
    (0.7023830413818359, -4.081103324890137),
    (1.5950485467910767, -2.7205495834350586),
    (1.615734577178955, -2.8396100997924805),
    (0.7679398059844971, -4.377574443817139),
)
