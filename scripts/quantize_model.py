"""Quantize Hugging Face safetensors weights to 4-bit MLX one shard at a time, to keep memory use low."""
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

QUANTIZATION = {"group_size": 64, "bits": 4}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json")


def quantize_shard(path):
    tensors = {}
    for name, weight in mx.load(str(path)).items():
        weight = weight.astype(mx.bfloat16)
        if weight.ndim == 2:
            base = name.removesuffix(".weight")
            tensors[name], tensors[f"{base}.scales"], tensors[f"{base}.biases"] = mx.quantize(weight, **QUANTIZATION)
        else:
            tensors[name] = weight
        mx.eval(tensors)
    return tensors


def main(source, target):
    target.mkdir(parents=True)
    weight_map = {}
    for shard in sorted(source.glob("model-*.safetensors")):
        tensors = quantize_shard(shard)
        mx.save_safetensors(str(target / shard.name), tensors, metadata={"format": "mlx"})
        weight_map.update(dict.fromkeys(tensors, shard.name))
    config = json.loads((source / "config.json").read_text())
    config["quantization"] = QUANTIZATION
    (target / "config.json").write_text(json.dumps(config, indent=2))
    (target / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    for name in TOKENIZER_FILES:
        shutil.copy(source / name, target / name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
