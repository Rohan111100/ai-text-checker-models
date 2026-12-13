"""Fetch human-written reference texts (pre-ChatGPT Wikipedia revisions, Project Gutenberg) for calibration."""
import json, re, sys, urllib.request, urllib.parse, pathlib

out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "ai-text-checker-calibration/1.0"}

def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read().decode("utf-8", "replace")

def wiki_2021(title):
    q = urllib.parse.urlencode({"action": "query", "prop": "revisions", "titles": title, "rvlimit": 1,
        "rvstart": "2021-06-01T00:00:00Z", "rvdir": "older", "rvprop": "content", "rvslots": "main",
        "format": "json", "formatversion": 2})
    t = json.loads(get("https://en.wikipedia.org/w/api.php?" + q))["query"]["pages"][0]["revisions"][0]["slots"]["main"]["content"]
    t = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    for _ in range(3): t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", t)
    t = re.sub(r"'{2,}", "", t); t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"^[=*#:;|!{].*$", "", t, flags=re.M)
    paras = [p.strip() for p in t.split("\n") if len(p.split()) > 40]
    return "\n\n".join(paras)[:9000]

def gutenberg(n):
    t = get(f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt")
    t = t[len(t)//3:]
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", t)]
    paras = [p for p in paras if len(p.split()) > 40]
    return "\n\n".join(paras[:12])

jobs = {
    "human_wiki_eic.txt": lambda: wiki_2021("East India Company"),
    "human_wiki_plassey.txt": lambda: wiki_2021("Battle of Plassey"),
    "human_wiki_climate.txt": lambda: wiki_2021("Climate change mitigation"),
    "human_wiki_education.txt": lambda: wiki_2021("Education"),
    "human_gutenberg_philosophy.txt": lambda: gutenberg(5827),
}
for name, fn in jobs.items():
    try:
        txt = fn()
        (out / name).write_text(txt)
        print(name, len(txt.split()), "words")
    except Exception as e:
        print("skip", name, e)
