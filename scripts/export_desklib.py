"""Export desklib/ai-text-detector-v1.01 (DeBERTa-v3-large) to a compressed ONNX model for the Android app,
plus tokenizer.json and reference vectors so the Kotlin tokenizer/runtime can be checked in tests."""
import json, sys, pathlib, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoConfig, PreTrainedModel
import onnxruntime as ort, numpy as np

MID = "desklib/ai-text-detector-v1.01"
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
samples = pathlib.Path(sys.argv[2])

class Desklib(PreTrainedModel):
    config_class = AutoConfig
    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()
    def forward(self, input_ids, attention_mask):
        h = self.model(input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        return self.classifier((h * m).sum(1) / m.sum(1).clamp(min=1e-9))

tok = AutoTokenizer.from_pretrained(MID)
tok.backend_tokenizer.save(str(out / "desklib_tokenizer.json"))
print("normalizer:", json.dumps(json.loads(tok.backend_tokenizer.to_str())["normalizer"])[:500])
print("pre_tokenizer:", json.dumps(json.loads(tok.backend_tokenizer.to_str())["pre_tokenizer"])[:500])
print("special:", tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, tok.unk_token_id)
model = Desklib.from_pretrained(MID).eval()

ids = tok("This is a test sentence for export.", return_tensors="pt")
fp32 = out / "desklib_fp32.onnx"
torch.onnx.export(model, (ids["input_ids"], ids["attention_mask"]), str(fp32),
    input_names=["input_ids", "attention_mask"], output_names=["logit"],
    dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "logit": {0: "b"}}, opset_version=17, dynamo=False)
# Compression candidates. Plain dynamic int8 (activations too) badly hurt DeBERTa on human text, so only
# weight-only schemes are tried. Every candidate also gets the word-embedding table stored as int8 with a
# per-row scale (standard ONNX ops). The smallest candidate that stays within MAX_DIFF of the full-precision
# model on every test segment, and never flips a verdict across 50%, is shipped.
import shutil, time, onnx
from onnx import numpy_helper, helper, TensorProto
from onnxruntime.quantization.matmul_nbits_quantizer import (MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig,
                                                            HQQWeightOnlyQuantConfig)
MAX_DIFF = 0.03

def is_ffn(n):
    return n.op_type == "MatMul" and ("/intermediate/dense" in n.name or ("/output/dense" in n.name and "/attention/" not in n.name))

def nbits(model, bits, block, include=None, hqq=False):
    if hqq:
        cfg = HQQWeightOnlyQuantConfig(block_size=block, bits=bits)
    else:
        cfg = DefaultWeightOnlyQuantConfig(block_size=block, is_symmetric=True, bits=bits)
    q = MatMulNBitsQuantizer(model, nodes_to_include=include, algo_config=cfg)
    q.process()
    return q.model.model

def int8_embeddings(m):
    inits = {i.name: i for i in m.graph.initializer}
    new_nodes = []
    for node in m.graph.node:
        if node.op_type == "Gather" and node.input[0] in inits:
            t = inits[node.input[0]]
            if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 10_000_000:
                w = numpy_helper.to_array(t)
                scale = (np.abs(w).max(axis=1, keepdims=True) / 127.0).astype(np.float32)
                scale[scale == 0] = 1.0
                qw = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
                t.CopyFrom(numpy_helper.from_array(qw, t.name))
                m.graph.initializer.append(numpy_helper.from_array(scale, t.name + "_scale"))
                o = node.output[0]; base = node.name or "emb"
                node.output[0] = o + "_q"
                new_nodes += [node,
                    helper.make_node("Gather", [t.name + "_scale", node.input[1]], [o + "_s"], name=base + "_scale_gather"),
                    helper.make_node("Cast", [o + "_q"], [o + "_f"], to=TensorProto.FLOAT, name=base + "_cast"),
                    helper.make_node("Mul", [o + "_f", o + "_s"], [o], name=base + "_dequant")]
                print("int8 embedding:", t.name, list(t.dims))
                continue
        new_nodes.append(node)
    del m.graph.node[:]; m.graph.node.extend(new_nodes)
    return m

def drop_weight_identities(m):
    """The export routes DeBERTa's shared query/key weights through Identity nodes, which hides them from the
    weight quantizer and leaves ~200 MB in float32. Point the MatMuls straight at the weights instead."""
    inits = {i.name for i in m.graph.initializer}
    alias = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity" and n.input[0] in inits}
    outs = {o.name for o in m.graph.output}
    alias = {k: v for k, v in alias.items() if k not in outs}
    keep = [n for n in m.graph.node if not (n.op_type == "Identity" and n.output[0] in alias)]
    for n in keep:
        for j, i in enumerate(n.input):
            if i in alias: n.input[j] = alias[i]
    del m.graph.node[:]; m.graph.node.extend(keep)
    print("removed weight Identity nodes:", len(alias))
    return m

onnx.save(drop_weight_identities(onnx.load(str(fp32))), str(fp32))
base = onnx.load(str(fp32))
ffn_names = [n.name for n in base.graph.node if is_ffn(n)]
print("FFN matmuls:", len(ffn_names), "of", sum(n.op_type == "MatMul" for n in base.graph.node))
builders = {
    "int8_all_b32": lambda m: nbits(m, 8, 32),
    "int8_all_b64": lambda m: nbits(m, 8, 64),
    "int8_all_b128": lambda m: nbits(m, 8, 128),
}

texts = []
for p in sorted(samples.glob("*.txt")):
    t = p.read_text()
    ids_all = tok(t, add_special_tokens=False)["input_ids"]
    for k in range(0, min(len(ids_all), 900), 300):
        seg = [tok.cls_token_id] + ids_all[k:k+300] + [tok.sep_token_id]
        texts.append((f"{p.name}#{k//300}", np.array([seg], dtype=np.int64)))
ref_probs = {}
with torch.no_grad():
    for name, ii in texts:
        ref_probs[name] = torch.sigmoid(model(torch.tensor(ii), torch.ones_like(torch.tensor(ii)))).item()

def evaluate(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), so)
    diffs, flips, times = [], 0, []
    for name, ii in texts:
        t0 = time.time()
        q = 1 / (1 + np.exp(-sess.run(None, {"input_ids": ii, "attention_mask": np.ones_like(ii)})[0][0][0]))
        times.append(time.time() - t0)
        diffs.append(abs(q - ref_probs[name])); flips += (q > 0.5) != (ref_probs[name] > 0.5)
    return max(diffs), float(np.mean(diffs)), flips, float(np.median(times))

best = None
for cname, build in builders.items():
    try:
        m = int8_embeddings(build(onnx.load(str(fp32))))
        path = out / f"cand_{cname}.onnx"
        onnx.save(m, str(path))
        mx, mean, flips, sec = evaluate(path)
        size = path.stat().st_size
        print(f"candidate {cname}: size={size/1e6:.0f}MB max_diff={mx:.3f} mean_diff={mean:.4f} flips={flips} sec_per_section(2 threads)={sec:.2f}")
        if mx < MAX_DIFF and flips == 0 and (best is None or size < best[1]):
            if best: best[2].unlink()
            best = (cname, size, path)
        else:
            path.unlink()
    except Exception as e:
        print("candidate", cname, "failed", repr(e)[:300])
if best is None:
    print("no compressed candidate is accurate enough; using full precision")
    shutil.copy(fp32, out / "desklib.onnx")
else:
    print("CHOSEN", best[0]); shutil.move(best[2], out / "desklib.onnx")
fp32.unlink()
for f in out.glob("*"): print(f.name, f.stat().st_size)
# Size breakdown of the shipped model, to see what still takes space.
_m = onnx.load(str(out / "desklib.onnx"))
_consumers = {}
for n in _m.graph.node:
    for i in n.input: _consumers.setdefault(i, []).append(n.op_type)
_rows = sorted(((len(t.raw_data) or np.prod(t.dims) * 4, t.name, TensorProto.DataType.Name(t.data_type), list(t.dims), _consumers.get(t.name, []))
                for t in _m.graph.initializer), reverse=True)
_by = {}
for b, name, dt, dims, cons in _rows: _by[(dt, tuple(sorted(set(cons))))] = _by.get((dt, tuple(sorted(set(cons)))), 0) + b
for k, v in sorted(_by.items(), key=lambda x: -x[1])[:12]: print(f"SIZE {v/1e6:8.1f}MB {k}")
for b, name, dt, dims, cons in _rows[:15]: print(f"BIG {b/1e6:7.1f}MB {dt} {dims} {name} -> {cons}")
print("node types:", {t: sum(n.op_type == t for n in _m.graph.node) for t in set(n.op_type for n in _m.graph.node)})

# Reference vectors: python token ids and torch / int8-onnx probabilities for the first 300 tokens of each sample.
sess = ort.InferenceSession(str(out / "desklib.onnx"))
ref = []
for p in sorted(samples.glob("*.txt")):
    text = p.read_text()[:3000]
    e = tok(text, truncation=True, max_length=302)
    ii = np.array([e["input_ids"]], dtype=np.int64); am = np.array([e["attention_mask"]], dtype=np.int64)
    with torch.no_grad():
        pt = torch.sigmoid(model(torch.tensor(ii), torch.tensor(am))).item()
    q = 1 / (1 + np.exp(-sess.run(None, {"input_ids": ii, "attention_mask": am})[0][0][0]))
    print(f"{p.name:34s} torch={pt*100:5.1f}%  app={q*100:5.1f}%")
    ref.append({"name": p.name, "text": text, "ids": e["input_ids"], "prob": float(q)})
(pathlib.Path(sys.argv[3])).write_text(json.dumps(ref))
