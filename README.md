# AI Text Checker — model files

The [AI Text Checker](https://github.com/harshrathod11/ai-text-checker) Android app downloads these once, on first launch, so the APK itself stays small. After that the app works offline.

The files are on the **Releases** page under the tag `models-v1`:

| File | What it is |
|---|---|
| `desklib.onnx`, `desklib_tokenizer.json` | AI-text detector: [desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01) (DeBERTa-v3-large), compressed to int8 ONNX |
| `distilgpt2.onnx`, `tokenizer.json` | [DistilGPT-2](https://huggingface.co/Xenova/distilgpt2) (quantized ONNX), for perplexity signals |
| `desklib_ref.json` | Reference outputs the app's tests compare against |
| `models.json` | Size and SHA-256 of every file; the app rejects downloads that don't match |

The **Publish models** workflow builds and uploads everything. Run it from the Actions tab, or push a change to `scripts/` or `samples/`.

`samples/` holds a few short texts used to check that compression didn't change the detector's scores.
