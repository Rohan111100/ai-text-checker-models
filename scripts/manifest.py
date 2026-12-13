"""Write models.json: name, size and SHA-256 of each published file. The app verifies downloads against it."""
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
files = ["tokenizer.json", "desklib_tokenizer.json", "distilgpt2.onnx", "desklib.onnx", "desklib_ref.json"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
print(json.dumps({"version": 1, "files": [{"name": n, "size": (out / n).stat().st_size, "sha256": sha(out / n)} for n in files]}, indent=1))
