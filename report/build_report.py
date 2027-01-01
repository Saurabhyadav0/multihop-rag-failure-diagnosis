"""Build report.pdf and failure_cases.md from the stored results."""
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from common import RESULTS, ROOT, TYPES, read_json
from metrics import contains
from prompts import ANSWER_RULES, BASELINE, DECOMPOSE, EVIDENCE_CHECK

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b8bcc2"
INK, MUTED = "#1f2328", "#5b626b"
LABELS = ["Inference", "Comparison", "Temporal", "Null"]
REPO = "https://github.com/Saurabhyadav0/multihop-rag-failure-diagnosis"

EVAL = read_json(RESULTS / "eval" / "summary.json")
DEV = read_json(RESULTS / "dev" / "summary.json")
SEARCH = read_json(RESULTS / "dev" / "retriever_comparison.json")
C, D, P = EVAL["conditions"], DEV["conditions"], EVAL["paired"]
FAIL = EVAL["failures"]

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=12.1, alignment=TA_JUSTIFY, spaceAfter=4.5,
                      textColor=INK)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=11, bulletIndent=2, spaceAfter=2.5)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=3,
                    keepWithNext=1)
TITLE = ParagraphStyle("title", parent=H1, fontSize=15.5, leading=19, spaceBefore=0)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=8, leading=10, textColor=MUTED, spaceAfter=6, alignment=0)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.9, leading=9.7, alignment=0, spaceAfter=0)
PROMPT = ParagraphStyle("prompt", parent=BODY, fontName="Courier", fontSize=6.9, leading=8.4, alignment=0, leftIndent=6)
HEAD = ParagraphStyle("head", parent=CELL, fontName="Helvetica-Bold")


def remaining_by_type():
    rows = read_json(RESULTS / "eval" / "conditions" / "improved.json")
    return Counter(r["type"] for r in rows if not r["correct"])


def pct(value, sign=""):
    """Percent with one decimal, rounding halves away from zero."""
    if value is None:
        return "n/a"
    return format((Decimal(str(value)) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP), sign + ".1f")


def p_value(row):
    return "p < 0.001" if row["mcnemar_p"] < 0.001 else f"p = {row['mcnemar_p']:.3f}"


def change(name, group=P):
    row = group[name]
    low, high = row["difference_ci95"]
    return (f"{pct(row['difference'], '+')} points, 95% CI {pct(low, '+')} to {pct(high, '+')}, "
            f"{row['gained']} gained, {row['lost']} lost, {p_value(row)}")


def right_when_answering(condition, qtype):
    row = C[condition]["yes_no_answered"][qtype]
    return f"{row['correct']} of {row['answered']}"


def table(rows, widths):
    body = [[Paragraph(str(x), HEAD if i == 0 else CELL) for x in row] for i, row in enumerate(rows)]
    return Table(body, colWidths=[w * 171 / sum(widths) * mm for w in widths], repeatRows=1, style=TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#d5d8dc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))


def style_axes(ax, grid):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c9cdd2")
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.grid(axis=grid, color="#e6e8eb", linewidth=0.7)
    ax.set_axisbelow(True)


def failure_figure(path):
    parts = [("generation", BLUE, "Generation"), ("interaction", ORANGE, "Interaction"), ("retrieval", AQUA, "Retrieval"),
             ("unsupported answer", GREY, "Unsupported answer")]
    fig, ax = plt.subplots(figsize=(6.9, 1.75))
    left = [0] * len(TYPES)
    for key, colour, label in parts:
        values = [FAIL["by_type"][t].get(key, 0) for t in TYPES]
        ax.barh(LABELS, values, left=left, color=colour, height=0.6, label=label, edgecolor="white", linewidth=1.5)
        for i, v in enumerate(values):
            if v > 2:
                ax.text(left[i] + v / 2, i, v, ha="center", va="center", fontsize=8, color=INK)
        left = [a + b for a, b in zip(left, values)]
    ax.invert_yaxis()
    style_axes(ax, "x")
    ax.set_xlabel("Wrong baseline answers (60 questions per type)", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def accuracy_figure(path):
    series = [("baseline", BLUE, "Baseline"), ("evidence_check_only", ORANGE, "Evidence check only"),
              ("improved", AQUA, "Improved (both parts)")]
    fig, ax = plt.subplots(figsize=(6.9, 2.15))
    for s, (name, colour, label) in enumerate(series):
        values = [100 * v for v in C[name]["accuracy_by_type"].values()]
        x = [i + (s - 1) * 0.27 for i in range(4)]
        ax.bar(x, values, width=0.25, color=colour, label=label)
        for a, v in zip(x, values):
            ax.text(a, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.plot([0.58, 2.42], [50, 50], color=MUTED, linewidth=1.3, linestyle=(0, (5, 3)))
    ax.text(2, 53, "always answering Yes: 50", fontsize=8, color=MUTED, ha="center")
    ax.set_xticks(range(4), LABELS)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)", fontsize=8, color=MUTED)
    style_axes(ax, "y")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure(path, width=168):
    image = Image(str(path))
    image.drawWidth, image.drawHeight = width * mm, width * mm * image.imageHeight / image.imageWidth
    return image


def results_table(names):
    rows = [["Condition", "Accuracy", "Inference", "Compar.", "Temporal", "Null", "Recall@6", "Compl.@6",
             "Wrongly abstains"]]
    for name, label in names:
        s = C[name]
        no_passages = name == "no_context"
        rows.append([label, pct(s["accuracy"]) + ("" if s["n"] == 240 else "*"),
                     *[pct(v) for v in s["accuracy_by_type"].values()],
                     "n/a" if no_passages else pct(s["evidence_recall"]),
                     "n/a" if no_passages else pct(s["evidence_completeness"]), pct(s["false_abstention"])])
    return table(rows, [43, 16, 16, 16, 16, 13, 16, 18, 20])


def outcome_table():
    outcomes = EVAL["generation_failure_outcomes"]
    kinds = ["correct", "refused", "no verdict", "wrong verdict", "wrong name"]
    rows = [[f"Same {FAIL['by_category']['generation']} questions, gold sentences given", "Correct", "Refused",
             "Neither Yes nor No", "Wrong Yes/No", "Wrong name"]]
    for name, label in (("oracle", "Baseline prompt"), ("oracle_evidence_check", "Evidence-check prompt")):
        rows.append([label, *[outcomes[name].get(kind, 0) for kind in kinds]])
    return table(rows, [58, 18, 18, 30, 24, 23])


def prompt(name, value):
    value = value.strip().replace("&", "&amp;").replace("<", "&lt;").replace("\n\n", "\n").replace("\n", "<br/>")
    return KeepTogether([Paragraph(f"<b>{name}</b>", BULLET), Paragraph(value, PROMPT)])


def load_cases():
    questions = {q["id"]: q for q in read_json(ROOT / "data" / "dev.json")}
    failures = {f["id"]: f for f in read_json(RESULTS / "dev" / "failures.json")}
    return [(case, questions[case["id"]], failures[case["id"]]) for case in read_json(HERE / "cases.json")]


def case_table(cases):
    rows = [["Question and answers", "Evidence and retrieval", "Failure type and cause", "After the improvement"]]
    for case, question, failure in cases:
        answer = failure["baseline"].split("\n")[0].rstrip(".")
        answer = answer if len(answer) < 60 else answer[:60].rsplit(" ", 1)[0] + " ..."
        rows.append([
            f"<b>{case['id']}</b> ({question['type'].split('_')[0]}). {question['question']}<br/>"
            f"<b>Reference:</b> {question['answer'].rstrip('.')}. <b>Baseline:</b> {answer}",
            f"<b>Gold:</b> {case['evidence']}<br/><b>Retrieved:</b> {case['retrieved']}",
            f"<b>{failure['category'].capitalize()}.</b> {case['cause']}", case["after"]])
    return table(rows, [56, 47, 42, 31])


def write_case_file(cases):
    results = {r["id"]: r for r in read_json(RESULTS / "dev" / "conditions" / "baseline.json")}
    chunks = {c["id"]: c for c in read_json(ROOT / "data" / "cache" / "chunks.json")}
    lines = ["# Failure cases in full", "", "Development-set questions the baseline answered wrongly. The report shows a "
             "shorter version. Generated by `report/build_report.py`.", ""]
    for case, question, failure in cases:
        lines += [f"## {case['id']}: {failure['category']}", "", f"**Question:** {question['question']}", "",
                  f"**Reference answer:** {question['answer']}", "", "**Gold evidence:**", ""]
        passages = [chunks[p["id"]] for p in results[case["id"]]["passages"]]
        for e in question["evidence"]:
            ranks = [str(i) for i, p in enumerate(passages, 1) if contains(p, e)]
            found = f"found at rank {', '.join(ranks)}" if ranks else "missed"
            lines.append(f"- {found}: {e['source']}, {e['date']}: {e['fact']}")
        if not question["evidence"]:
            lines.append("- none (unanswerable question)")
        lines += ["", "**Retrieved passages:**", ""]
        lines += [f"{i}. `{p['id']}` {p['source']}, {p['date']}, {p['title']}"
                  for i, p in enumerate(results[case["id"]]["passages"], 1)]
        lines += ["", "| Condition | Answer |", "|---|---|"]
        lines += [f"| {name} | {' '.join(failure[name].split()).replace('|', '/')} |"
                  for name in ("baseline", "oracle", "gold_in_context", "improved") if failure[name] is not None]
        lines += ["", f"**Cause:** {case['cause']}", "", f"**After the improvement:** {case['after']}", ""]
    (HERE / "failure_cases.md").write_text("\n".join(lines))


def content(cases):
    def text(value):
        return Paragraph(value, BODY)

    def heading(value):
        return Paragraph(value, H1)

    def bullets(*values):
        return [Paragraph(v, BULLET, bulletText="\u2022") for v in values]

    base, best = C["baseline"], C["improved"]
    by, fixed = FAIL["by_category"], FAIL["fixed_by_category"]
    wrong_answerable = FAIL["total"] - by["unsupported answer"]
    new = EVAL["accuracy_new_articles_only"]
    k4, k6, k10 = D["baseline_k4"], D["baseline"], D["baseline_k10"]
    bm25, dense, hybrid = (SEARCH[m]["recall@6"] for m in ("bm25", "dense", "hybrid"))
    plan, filtered = SEARCH["decomposition+bm25"]["recall@6"], SEARCH["decomposition+bm25+publisher filter"]["recall@6"]
    left = remaining_by_type()
    plural, cut = EVAL["plural_variants_accepted"], EVAL["missing_final_answers"]["improved"]
    cost = read_json(RESULTS / "eval" / "token_counts.json")
    complete_n = round(base["evidence_completeness"] * 180)
    complete_right = round(base["accuracy_when_complete"] * complete_n)
    first = EVAL["generation_failure_outcomes"]["oracle"]
    second = EVAL["generation_failure_outcomes"]["oracle_evidence_check"]
    no_attempt = first["refused"] + first["no verdict"]
    dev_first = DEV["generation_failure_outcomes"]["oracle"]
    dev_no_attempt = dev_first["refused"] + dev_first["no verdict"]
    dev_by = DEV["failures"]["by_category"]
    answerable, null = EVAL["paired_answerable"], EVAL["paired_null"]

    return [
        Paragraph("Failure Diagnosis and Improvement of Retrieval and Generation in Multi-hop RAG Systems", TITLE),
        Paragraph(f'Saurabh Yadav. Research mini-project for the DATA-UX Lab, Kongju National University. '
                  f'Code and question-level results: <link href="{REPO}" color="#257de0">{REPO}</link>', CAPTION),

        heading("1. Objective and problem definition"),
        text("A multi-hop question needs facts from several documents. When a retrieval-augmented generation (RAG) system "
             "answers one wrongly, the accuracy score does not say why: the evidence may never have been retrieved, or it "
             "may have been retrieved and not used. The two faults need different repairs. This project asks (1) how much "
             "of a basic RAG system's failure on MultiHop-RAG comes from retrieval and how much from generation, (2) "
             "whether an improvement aimed at the diagnosed causes helps, and (3) which part of it does the work."),
        text(f"<b>Main findings.</b> Generation was the larger problem. Giving the model exactly the right evidence repaired "
             f"only {P['baseline -> oracle']['gained']} of its {wrong_answerable} wrong answers to answerable questions, mostly because "
             f"it refused or gave no verdict, not because it reasoned wrongly. The "
             f"improvement raised accuracy from {pct(base['accuracy'])}% to {pct(best['accuracy'])}% on 240 held-out "
             f"questions ({p_value(P['baseline -> improved'])}). Almost all of that came from a prompt that makes the model "
             f"check evidence before answering. Better retrieval found more evidence but added no significant accuracy, and "
             f"the gain on temporal questions cannot be told apart from guessing."),

        heading("2. Dataset and experimental design"),
        text("<b>Data.</b> MultiHop-RAG (Tang and Yang, 2024) has 2,556 questions over 609 news articles, with gold evidence "
             "sentences. I sampled 120 development questions (30 of each type) and 240 evaluation questions (60 of each "
             "type): inference (name an entity), comparison and temporal (yes or no), and null (unanswerable; the right "
             "response is \"Insufficient Information\"). Yes and No are balanced 50/50, because otherwise always answering "
             "the common one would score well, and repeated inference answers are capped. The splits share no question and no "
             "evidence sentence, but 23 of the 202 evaluation evidence articles also occur in development. Every design "
             "decision used the development set only, and the design was committed before the evaluation run started. One control was added afterwards (Section 6)."),
        text("<b>Metrics.</b> <i>Evidence Recall@K</i> is the share of gold sentences found in the top K passages of the right "
             "article. <i>Evidence Completeness@K</i> is the share of questions with all of them found. <i>Answer accuracy</i> "
             "compares the Yes/No verdict, or the normalised words of an entity. <i>Insufficient-information handling</i> is "
             "the share of null questions declined, reported together with the share of answerable questions wrongly declined. "
             "Conditions are compared on the same questions with the exact McNemar test and bootstrap 95% confidence "
             "intervals (CI)."),
        text("<b>Diagnostic conditions.</b> All use the same LLM, decoding settings and questions, and no condition shows the "
             "model a reference answer. <i>Oracle</i> replaces the retrieved passages with the gold sentences. <i>Gold in "
             "context</i> keeps the six retrieved passages but swaps missing gold passages in for the lowest-ranked wrong "
             "ones, which separates missing evidence from distracting text. <i>Gold removed</i> deletes every gold passage: "
             "correct answers here did not come from the marked evidence. <i>No context</i> gives no passages."),

        heading("3. Baseline"),
        text(f"Articles are cut into passages of whole sentences, up to 180 words with a two-sentence overlap (8,427 passages). "
             f"BM25 returns the top six. Mistral-7B-Instruct-v0.3 (4-bit, greedy decoding) answers with a prompt adapted from "
             f"the benchmark (all prompts are in the appendix). The model has open weights and runs on a laptop, so every "
             f"answer can be reproduced without a paid service. Reasons for the other settings, from development data: "
             f"BM25 had Recall@6 of {pct(bm25)}%, against "
             f"{pct(hybrid)}% for a hybrid with multilingual-e5-small and {pct(dense)}% for that dense retriever alone, since "
             f"the questions name publishers, people and companies. For K = 4, 6 and 10, recall was "
             f"{pct(k4['evidence_recall'])}%, {pct(k6['evidence_recall'])}% and {pct(k10['evidence_recall'])}%, and accuracy "
             f"{pct(k4['accuracy'])}%, {pct(k6['accuracy'])}% and {pct(k10['accuracy'])}%. "
             f"Neither accuracy difference from K = 6 is significant, so more evidence did not mean better answers. This check "
             f"was run after the design was fixed, and K = 6 was kept. Passages of 260 words reached "
             f"{pct(SEARCH['bm25, 260-word chunks, overlap 2']['recall@6'])}% recall, but with "
             f"about 40% more text; 180 words with K = 8 gives nearly the same recall for a similar amount of text. Overlap "
             f"made no real difference."),

        heading("4. Oracle results and interpretation"),
        results_table([("no_context", "No context"), ("baseline", "Baseline"), ("gold_in_context", "Gold in context"),
                       ("oracle", "Oracle"), ("gold_removed", "Gold removed")]),
        Paragraph("Table 1. Diagnostic conditions on the evaluation set, in percent. All use the baseline prompt. * 180 "
                  f"answerable questions only; the baseline scores {pct(base['accuracy_answerable'])} on these. \"Wrongly "
                  "abstains\" is the share of answerable questions declined.", CAPTION),
        text(f"Oracle evidence helps, but modestly: from {pct(base['accuracy_answerable'])}% to "
             f"{pct(C['oracle']['accuracy_answerable'])}% on answerable questions ({change('baseline -> oracle')}). Inference "
             f"questions are nearly solved, while comparison and temporal questions stay far below 50%. The model still "
             f"declines {pct(C['oracle']['false_abstention'])}% of answerable questions while looking at the exact evidence. "
             f"Adding the gold passages among distractors gives no clear gain ({change('baseline -> gold_in_context')}). "
             f"Retrieval that merely finds the evidence would therefore not have been enough."),
        text(f"Gold removed warns against reading accuracy as understanding. With every gold passage deleted, the baseline "
             f"still gets {pct(C['gold_removed']['accuracy'])}% of answerable questions right, close to its normal "
             f"{pct(base['accuracy_answerable'])}%. The difference is not significant "
             f"({change('gold_removed -> baseline')}): with this prompt, having the gold passages hardly changes accuracy. "
             f"Some correct answers are lucky Yes answers, and some come from related text that is not marked as gold."),

        heading("5. Failure case analysis"),
        text("Each wrong baseline answer is assigned by which repair works. <b>Generation:</b> still wrong with oracle "
             "evidence. <b>Retrieval:</b> right with the oracle and also once the gold passages are added. "
             "<b>Interaction:</b> right only with the gold sentences alone, so the surrounding text is part of the problem. "
             "<b>Unsupported answer:</b> a null question that was answered."),
        KeepTogether([figure(HERE / "failures.png"),
                      Paragraph(f"Figure 1. The {FAIL['total']} wrong baseline answers on the evaluation set, by cause: "
                                f"{by['generation']} generation, {by['interaction']} interaction, {by['retrieval']} "
                                f"retrieval, {by['unsupported answer']} unsupported.", CAPTION)]),
        text(f"\"Generation\" does not mean that retrieval worked: in {FAIL['incomplete_evidence']['generation']} of these "
             f"{by['generation']} cases evidence was also missing, but supplying it would not have been enough. Wrong or "
             f"debatable reference labels also land here. Direct observation points the same way: of the {complete_n} "
             f"answerable questions for which BM25 found all the evidence, the baseline answered only {complete_right} "
             f"correctly."),
        KeepTogether([outcome_table(),
                      Paragraph("Table 2. What the model does on the generation failures when it is given exactly the gold "
                                "sentences.", CAPTION)]),
        text(f"<b>Why generation fails.</b> In {no_attempt} of the {by['generation']} cases the model does not reach a wrong "
             f"conclusion; it reaches none. It refuses {first['refused']} times and gives neither Yes nor No "
             f"{first['no verdict']} times, although the evidence is complete. The development set had shown "
             f"the same pattern ({dev_no_attempt} of {DEV['failures']['by_category']['generation']}), which is why the "
             f"improvement in Section 6 changes the prompt. Table 3 examines nine development failures, which are the ones that guided the design. "
             f"They cover all four failure types but are not a proportional sample: {dev_by['generation']} of the "
             f"{DEV['failures']['total']} development failures were generation failures and only {dev_by['retrieval']} were "
             f"pure retrieval failures. The full passages and answers are in <i>report/failure_cases.md</i>."),
        case_table(cases),
        Paragraph("Table 3. Nine failure cases from the development set.", CAPTION),
        text("Three patterns repeat. The single query lets one publisher or one phrase take every slot (q2394, q2555). The "
             "model treats a comparison that no article states as missing information (q0211, q0314). And when the evidence is "
             "absent or crowded, it prefers a plausible name to an abstention (q0390, q0068, q0177)."),

        heading("6. Proposed improvement"),
        *bullets(
            f"<b>Query decomposition with a publisher filter</b> targets retrieval. The LLM rewrites the question as two to four "
            f"lines of publisher, date and search words. Each line is searched within its publisher, the whole question is "
            f"searched too, and the lists are interleaved to the same six passages. On development data Recall@6 rose from "
            f"{pct(bm25)}% to {pct(plan)}% with decomposition and {pct(filtered)}% with the filter.",
            "<b>Evidence check</b> targets generation and unsupported answers. The model first writes one short line per "
            "report the question mentions, or NOT FOUND, and then a final answer. It is told that the passages do not state "
            "the comparison and that it must decide, and to abstain only if a report is NOT FOUND. Whether it is asked for "
            "Yes/No or a name depends on the wording of the question, never on the dataset's label."),
        text(f"Both parts were run alone and together, so each one's contribution can be measured. <b>A later control.</b> "
             f"The baseline index holds passage text only, although many questions name the publisher. Adding the publisher name "
             f"to each indexed passage raises development Recall@6 to {pct(SEARCH['bm25, publisher indexed']['recall@6'])}%. "
             f"This came up in a review after the main evaluation and was run as an extra control on the evaluation set, with "
             f"both prompts, to check that the baseline had not been made too weak."),

        heading("7. Results and comparison"),
        results_table([("baseline", "Baseline"), ("decomposition_only", "Decomposition only"),
                       ("evidence_check_only", "Evidence check only"), ("improved", "Improved (both)"),
                       ("source_indexed", "Publisher indexed"),
                       ("source_indexed_evidence_check", "Publisher index + evid. check"),
                       ("oracle_evidence_check", "Oracle + evidence check"),
                       ("gold_removed_evidence_check", "Gold removed + evidence check")]),
        Paragraph(f"Table 4. The improvement on the same evaluation set, in percent. * 180 answerable questions only; the "
                  f"improved system scores {pct(best['accuracy_answerable'])} on these.", CAPTION),
        *bullets(
            f"<b>Overall.</b> The improved system changes accuracy by {change('baseline -> improved')}. Counting only "
            f"the {new['baseline']['n']} questions whose evidence articles never occur in development, the scores "
            f"are {pct(new['baseline']['accuracy'])}% and {pct(new['improved']['accuracy'])}%.",
            f"<b>The evidence check does most of the work.</b> Alone it adds {change('baseline -> evidence_check_only')}. With "
            f"oracle evidence it moves accuracy from {pct(C['oracle']['accuracy'])}% to "
            f"{pct(C['oracle_evidence_check']['accuracy'])}%, repairing {P['oracle -> oracle_evidence_check']['gained']} "
            f"of 95 wrong answers. Table 2 shows how: refusals fall from {first['refused']} to {second['refused']}, but wrong "
            f"verdicts rise from {first['wrong verdict']} to {second['wrong verdict']}. The prompt makes the model decide; it does not "
            f"make every decision good.",
            f"<b>The new prompt does use the evidence.</b> On the same BM25 ranking, having the gold passages is worth "
            f"{change('gold_removed_evidence_check -> evidence_check_only')}. With the baseline prompt it was worth only "
            f"{pct(P['gold_removed -> baseline']['difference'], '+')}."),
        KeepTogether([figure(HERE / "accuracy.png"),
                      Paragraph("Figure 2. Accuracy by question type on the evaluation set (60 questions each).", CAPTION)]),
        *bullets(
            f"<b>Decomposition finds more, but does not clearly answer more.</b> Recall@6 rises from "
            f"{pct(base['evidence_recall'])}% to {pct(best['evidence_recall'])}% and completeness from "
            f"{pct(base['evidence_completeness'])}% to {pct(best['evidence_completeness'])}%. Added to the evidence check, it "
            f"changes accuracy by {change('evidence_check_only -> improved')}. Two effects cancel: on answerable questions "
            f"{change('evidence_check_only -> improved', answerable)}; on null questions "
            f"{change('evidence_check_only -> improved', null)}. Passages from the right publisher look relevant even when "
            f"the answer is not there.",
            f"<b>No sign that the index handicapped the baseline.</b> Indexing the publisher raises evaluation Recall@6 only from "
            f"{pct(base['evidence_recall'])}% to {pct(C['source_indexed']['evidence_recall'])}%, so the development gain did "
            f"not carry over. Baseline accuracy changes by {change('baseline -> source_indexed')}, and the improved system "
            f"still leads by {change('source_indexed -> improved')}. With the evidence check, this index scores "
            f"{pct(C['source_indexed_evidence_check']['accuracy'])}% with one LLM call, against {pct(best['accuracy'])}% for "
            f"the improved system with two (p = {P['source_indexed_evidence_check -> improved']['mcnemar_p']:.3f}). Overall "
            f"accuracy therefore gives no reason to pay for decomposition.",
            f"<b>Comparison gains look real; temporal gains do not.</b> When the improved system gives a Yes/No verdict, it is "
            f"right for {right_when_answering('improved', 'comparison_query')} comparison questions but only "
            f"{right_when_answering('improved', 'temporal_query')} temporal ones, no better than a coin. Even with oracle "
            f"evidence it is {right_when_answering('oracle_evidence_check', 'temporal_query')}. Temporal accuracy rose because "
            f"the model abstains less, not because it judges change over time better, and it stays below the 50% that always "
            f"answering Yes would score."),
        text(f"<b>Failure types fixed.</b> The improvement repaired {fixed['retrieval']} of {by['retrieval']} retrieval, "
             f"{fixed['interaction']} of {by['interaction']} interaction, {fixed['generation']} of {by['generation']} "
             f"generation and {fixed['unsupported answer']} of {by['unsupported answer']} unsupported failures. It also broke "
             f"{P['baseline -> improved']['lost']} answers that had been right. <b>Remaining failures.</b> Of the "
             f"{sum(left.values())} questions it still gets wrong, {left['temporal_query']} are temporal, "
             f"{left['comparison_query']} comparison, {left['null_query']} null and "
             f"{left['inference_query']} inference. Reading a sample shows wrong logic after correct notes (q1491: asked "
             f"whether one report came first, the model says No, and with oracle evidence it says No while noting that it did "
             f"come first), and borrowed facts on null questions (q0729: it answers with a university from an unrelated story)."),

        heading("8. Limitations and conclusion"),
        *bullets(
            "<b>Accuracy overstates reasoning.</b> Balanced yes/no questions reward any verdict half of the time. With all gold "
            f"passages removed, the evidence-check prompt still scores {pct(C['gold_removed_evidence_check']['accuracy'])}%, "
            f"against {pct(C['evidence_check_only']['accuracy_answerable'])}% with its normal BM25 passages.",
            f"<b>Part of the gain is answer form.</b> The benchmark's prompt asks for \"a word or entity\", and 26 baseline "
            f"answers to yes/no questions are neither Yes nor No (\"Consistent\", \"Shifted\"). Even if all 26 were counted as "
            f"correct, the improved system would still lead by {change('baseline_missing_verdicts_accepted -> improved', EVAL)}.",
            "<b>Question form gives a hint.</b> In MultiHop-RAG almost all null questions ask for a name. The prompt's "
            "answer rule depends on question form, so the null results may not transfer to unanswerable yes/no questions.",
            f"<b>Scoring is rule-based and errs both ways.</b> Five baseline null answers count as abstentions although they "
            f"also offer a name or go on answering; a stricter rule would lower the baseline from 93 to 88 correct. In the "
            f"other direction, \"Sportsbook\" is rejected for \"Sportsbooks\". Accepting such variants gives the baseline "
            f"{plural['correct']['baseline']} and the improved system {plural['correct']['improved']} correct, a lead of "
            f"{pct(plural['baseline -> improved']['difference'], '+')} points. Also, {cut['n']} improved outputs reached the "
            f"260-token limit before a final answer; {cut['correct']} of them was scored correct from its notes.",
            "<b>Scope.</b> One 4-bit 7B model, one seed, one benchmark. The oracle context is also shorter than the retrieved "
            "one, so its gain mixes better evidence with less text. The publisher filter only helps when questions name "
            "publishers. Some labels are debatable, and I did not correct them.",
            f"<b>Cost.</b> Per question, the improved system uses two LLM calls instead of one, about "
            f"{cost['improved']['prompt_tokens']:,} prompt tokens instead of {cost['baseline']['prompt_tokens']:,}, and "
            f"{cost['improved']['output_tokens']} output tokens instead of {cost['baseline']['output_tokens']}."),
        text("<b>Conclusion.</b> For this system the bottleneck was using evidence more than finding it. A prompt that makes the "
             "model record evidence before deciding gave most of the improvement, while a large gain in retrieval recall gave "
             "almost none. If I had to keep one part, I would keep the evidence check. The next steps I would test are a "
             "verification step that rejects notes not supported by their passage, aimed at null questions, and explicit date "
             "ordering for temporal questions, both also on a larger model."),

        heading("Use of AI tools"),
        text("Claude Code (Anthropic) was used throughout this project: to help design the experiments, write and debug the "
             "code, run the experiments, analyse the failures, and draft this report and the README. All reported numbers "
             "come from the experiment outputs stored in the repository."),
        Paragraph("Reference: Y. Tang and Y. Yang. MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop "
                  "Queries. COLM 2024.", CAPTION),

        heading("Appendix: prompts"),
        prompt("Baseline", BASELINE),
        prompt("Evidence check", EVIDENCE_CHECK),
        prompt("Answer rule, yes/no questions", ANSWER_RULES["yes_no"]),
        prompt("Answer rule, other questions", ANSWER_RULES["entity"]),
        prompt("Query decomposition", DECOMPOSE),
    ]


def page_number(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawCentredString(A4[0] / 2, 9 * mm, str(doc.page))


def main():
    failure_figure(HERE / "failures.png")
    accuracy_figure(HERE / "accuracy.png")
    cases = load_cases()
    write_case_file(cases)
    SimpleDocTemplate(
        str(HERE / "report.pdf"), pagesize=A4, leftMargin=17 * mm, rightMargin=17 * mm, topMargin=14 * mm,
        bottomMargin=15 * mm, title="Failure Diagnosis and Improvement in Multi-hop RAG", author="Saurabh Yadav",
        invariant=1,
    ).build(content(cases), onFirstPage=page_number, onLaterPages=page_number)


if __name__ == "__main__":
    main()
