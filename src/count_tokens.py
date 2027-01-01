"""Mean prompt and output tokens per evaluation question, rebuilt from the stored passages and answers."""
from transformers import AutoTokenizer

from common import CONFIG, RESULTS, ROOT, read_json, write_json
from prompts import BASELINE, DECOMPOSE, evidence_check, format_context


def main():
    tokenizer = AutoTokenizer.from_pretrained(ROOT / CONFIG["generation"]["model_path"])
    chunks = {c["id"]: c for c in read_json(ROOT / "data" / "cache" / "chunks.json")}

    def prompt_tokens(prompt):
        return len(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=False))

    def output_tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    table = {}
    for name in ("baseline", "decomposition_only", "evidence_check_only", "improved"):
        rows = read_json(RESULTS / "eval" / "conditions" / f"{name}.json")
        prompt = output = 0
        for r in rows:
            context = format_context([chunks[p["id"]] for p in r["passages"]])
            if "reasoning" in r:
                prompt += prompt_tokens(evidence_check(r["question"], context))
            else:
                prompt += prompt_tokens(BASELINE.format(question=r["question"], context=context))
            output += output_tokens(r.get("reasoning", r["prediction"]))
            if "plan" in r:
                # Only the parsed plan is stored, so this slightly undercounts the decomposition output.
                prompt += prompt_tokens(DECOMPOSE.format(question=r["question"]))
                output += output_tokens("\n".join(" | ".join(step.values()) for step in r["plan"]))
        table[name] = {"llm_calls": 1 + ("plan" in rows[0]), "prompt_tokens": round(prompt / len(rows)),
                       "output_tokens": round(output / len(rows))}
        print(name, table[name])
    write_json(RESULTS / "eval" / "token_counts.json", table)


if __name__ == "__main__":
    main()
