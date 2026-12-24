import gc
import glob
import json
import shutil
import sys
from pathlib import Path
import mlx.core as mx
mx.set_cache_limit(0)
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True)
wm, total = {}, 0
files = sorted(glob.glob(str(src/'model-*.safetensors')))
for i, f in enumerate(files, 1):
    out = {}
    for k, v in mx.load(f).items():
        if v.ndim == 2:
            q, s, b = mx.quantize(v.astype(mx.bfloat16), group_size=64, bits=4)
            base = k.removesuffix('.weight')
            new = {k: q, base+'.scales': s, base+'.biases': b}
        else:
            new = {k: v.astype(mx.bfloat16)}
        mx.eval(list(new.values())); out.update(new); del v
    name = f'model-{i:05d}-of-{len(files):05d}.safetensors'
    mx.save_safetensors(str(dst/name), out, metadata={'format':'mlx'})
    for k, a in out.items(): wm[k] = name; total += a.nbytes
    del out; gc.collect()
    free = shutil.disk_usage(dst).free/1e9; print(name, 'free GB', round(free,1), flush=True)
    if free < 1.5: shutil.rmtree(dst); sys.exit('disk low, aborted')
cfg = json.load(open(src/'config.json')); cfg['quantization'] = cfg['quantization_config'] = {'group_size':64,'bits':4}
json.dump(cfg, open(dst/'config.json','w'), indent=1)
json.dump({'metadata':{'total_size':total},'weight_map':wm}, open(dst/'model.safetensors.index.json','w'))
for n in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json','generation_config.json']: shutil.copy(src/n, dst/n)
