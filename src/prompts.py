import re

BASELINE = (
    "Below is a question followed by some context from different sources. "
    "Please answer the question based on the context. The answer to the question is a word or entity. "
    "If the provided information is insufficient to answer the question, respond 'Insufficient Information'. "
    "Answer directly without explanation.\n\n"
    "Question: {question}\n\nContext:\n\n{context}"
)


def format_context(passages):
    return "\n\n".join(
        f"[{i}] {p['source']}, {p['date']}, \"{p['title']}\"\n{p['text']}" for i, p in enumerate(passages, 1)
    ) or "(none)"


DECOMPOSE = """Break the question into the separate news reports a reader would need to look up.
Write one line per report in the form: SOURCE | DATE | SEARCH WORDS
SOURCE is the publisher named in the question, or ANY. DATE is YYYY-MM-DD, or ANY.
SEARCH WORDS are the names and topic of that report, without the publisher.
Write between 2 and 4 lines and nothing else.

Question: Did the Reuters article on Nokia's network contracts and the Wired report on Ericsson's layoffs, published on March 3, 2022, both describe falling demand for 5G equipment?
Reuters | ANY | Nokia network contracts 5G equipment demand
Wired | 2022-03-03 | Ericsson layoffs 5G equipment demand

Question: Which company, covered by both Reuters and BBC Sport, sponsors a cycling team and was fined for late accounts?
Reuters | ANY | company fined late accounts
BBC Sport | ANY | company sponsors cycling team

Question: {question}
"""

EVIDENCE_CHECK = (
    "Below is a question followed by some context from different sources. "
    "Answer the question using only the context.\n\n"
    "Question: {question}\n\nContext:\n\n{context}\n\n"
    "Work in two steps.\n"
    "Step 1. For each report the question refers to, write one line of at most 25 words: the passage number and "
    "what it says about the claim. Write NOT FOUND if no passage is about it.\n"
    "Step 2. Write one last line: 'Final answer:' followed by {answer_rule}\n\n"
    "Question: {question}"
)

ANSWER_RULES = {
    "yes_no": (
        "Yes or No, and nothing else. Decide by comparing the lines from step 1 yourself, because the passages "
        "do not state the comparison. Write Insufficient Information only if a report is NOT FOUND."
    ),
    "entity": (
        "only the name or short phrase the question asks for. Write Insufficient Information if the reports "
        "the question depends on are NOT FOUND."
    ),
}

QUESTION_WORD = re.compile(
    r"(?:^|,\s+(?:and\s+)?)(which|who|whose|what|where|"
    r"did|does|do|is|are|was|were|has|have|had|can|could|would|will)\b", re.I)


def question_form(question):
    match = QUESTION_WORD.search(question)
    wh = {"which", "who", "whose", "what", "where"}
    return "entity" if match and match.group(1).lower() in wh else "yes_no"


def evidence_check(question, context):
    return EVIDENCE_CHECK.format(
        question=question, context=context, answer_rule=ANSWER_RULES[question_form(question)])
