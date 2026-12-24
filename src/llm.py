from common import CONFIG, ROOT

CFG = CONFIG["generation"]


class LLM:
    def __init__(self):
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        self.model, self.tokenizer = load(str(ROOT / CFG["model_path"]))
        self.sampler = make_sampler(temp=CFG["temperature"])

    def __call__(self, prompt, max_tokens=None):
        from mlx_lm import generate

        tokens = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True)
        text = generate(self.model, self.tokenizer, prompt=tokens, sampler=self.sampler,
                        max_tokens=max_tokens or CFG["max_tokens"])
        return text.strip()
