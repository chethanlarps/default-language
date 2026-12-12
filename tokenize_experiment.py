"""Tokenize FLORES-200 devtest (English, Simplified Chinese, Traditional Chinese)
and UDHR Article 1 under 6 published tokenizers. Writes CSVs and a JSON file
with the byte length of every token so the splits can be redrawn exactly.

Usage: python tokenize_experiment.py <flores_devtest_dir> <tokenizer_json_dir> <out_dir>
"""
import csv, json, sys, os
import tiktoken
from tokenizers import Tokenizer

FLORES, TOKDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)

LANGS = [("en", "eng_Latn"), ("zhs", "zho_Hans"), ("zht", "zho_Hant")]
UDHR = {
    "en": "All human beings are born free and equal in dignity and rights. They are endowed with reason and conscience and should act towards one another in a spirit of brotherhood.",
    "zhs": "人人生而自由，在尊严和权利上一律平等。他们赋有理性和良心，并应以兄弟关系的精神相对待。",
    "zht": "人人生而自由，在尊嚴和權利上一律平等。他們賦有理性和良心，並應以兄弟關係的精神相對待。",
}

# GPT-2 style byte <-> unicode table used by byte-level BPE vocab files
def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}
BYTE_DEC = _byte_decoder()

def tiktoken_pieces(name):
    enc = tiktoken.get_encoding(name)
    return lambda text: [enc.decode_single_token_bytes(t) for t in enc.encode(text)]

def bytelevel_pieces(path):
    tok = Tokenizer.from_file(path)
    def f(text):
        e = tok.encode(text, add_special_tokens=False)
        return [bytes(BYTE_DEC[c] for c in t) for t in e.tokens]
    return f

def sentencepiece_pieces(path):
    tok = Tokenizer.from_file(path)
    def f(text):
        e = tok.encode(text, add_special_tokens=False)
        out = []
        for t in e.tokens:
            if t.startswith("<0x") and t.endswith(">") and len(t) == 6:
                out.append(bytes([int(t[3:5], 16)]))
            else:
                out.append(t.replace("▁", " ").encode("utf-8"))
        return out
    return f

TOKENIZERS = [
    ("cl100k_base", "OpenAI cl100k_base (GPT-4, GPT-3.5)", "US", tiktoken_pieces("cl100k_base")),
    ("llama3", "Meta Llama 3", "US", bytelevel_pieces(f"{TOKDIR}/llama3.json")),
    ("o200k_base", "OpenAI o200k_base (GPT-4o)", "US", tiktoken_pieces("o200k_base")),
    ("gemma3", "Google Gemma 3", "US", sentencepiece_pieces(f"{TOKDIR}/gemma3.json")),
    ("qwen3", "Alibaba Qwen3", "China", bytelevel_pieces(f"{TOKDIR}/qwen3.json")),
    ("deepseekv3", "DeepSeek V3", "China", bytelevel_pieces(f"{TOKDIR}/deepseekv3.json")),
]

corpus = {k: [l.rstrip("\n") for l in open(f"{FLORES}/{f}.devtest", encoding="utf-8")] for k, f in LANGS}
N = len(corpus["en"])

def check(pieces, text, tid):
    got = b"".join(pieces)
    want = text.encode("utf-8")
    if got != want:
        raise SystemExit(f"{tid}: pieces do not rebuild the text: {text[:40]!r}")

totals = {t[0]: {k: 0 for k, _ in LANGS} for t in TOKENIZERS}
splits = {t[0]: {k: [] for k, _ in LANGS} for t in TOKENIZERS}
rows = []
for tid, label, built, fn in TOKENIZERS:
    for k, _ in LANGS:
        for i, text in enumerate(corpus[k]):
            p = fn(text)
            check(p, text, tid)
            totals[tid][k] += len(p)
            splits[tid][k].append([len(x) for x in p])
            rows.append((i + 1, tid, k, len(p)))

with open(f"{OUT}/corpus_flores200_devtest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["sentence_id", "english", "simplified_chinese", "traditional_chinese"])
    for i in range(N): w.writerow([i + 1, corpus["en"][i], corpus["zhs"][i], corpus["zht"][i]])

with open(f"{OUT}/token_counts_per_sentence.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["sentence_id", "tokenizer", "english", "simplified_chinese", "traditional_chinese"])
    for tid, *_ in TOKENIZERS:
        for i in range(N):
            w.writerow([i + 1, tid] + [len(splits[tid][k][i]) for k, _ in LANGS])

with open(f"{OUT}/summary_by_tokenizer.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["tokenizer", "built_in", "english", "simplified_chinese", "traditional_chinese", "simplified_div_english", "traditional_div_simplified"])
    for tid, label, built, _ in TOKENIZERS:
        t = totals[tid]
        w.writerow([label, built, t["en"], t["zhs"], t["zht"], round(t["zhs"] / t["en"], 2), round(t["zht"] / t["zhs"], 2)])

udhr = {}
with open(f"{OUT}/udhr_article1_token_splits.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["tokenizer", "language", "position", "piece", "bytes_hex", "is_whole_text"])
    for tid, label, built, fn in TOKENIZERS:
        udhr[tid] = {}
        for k, _ in LANGS:
            p = fn(UDHR[k]); check(p, UDHR[k], tid)
            udhr[tid][k] = [len(x) for x in p]
            for j, x in enumerate(p):
                try: s, ok = x.decode("utf-8"), 1
                except UnicodeDecodeError: s, ok = "", 0
                w.writerow([label, k, j + 1, s, x.hex(), ok])

json.dump({
    "tokenizers": [{"id": t[0], "label": t[1], "built": t[2]} for t in TOKENIZERS],
    "totals": totals, "corpus": corpus, "splits": splits,
    "udhr_text": UDHR, "udhr": udhr,
}, open(f"{OUT}/site_data.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

for tid, label, built, _ in TOKENIZERS:
    t = totals[tid]
    print(f"{label:38s} {t['en']:7d} {t['zhs']:7d} {t['zht']:7d}  {t['zhs']/t['en']:.2f} {t['zht']/t['zhs']:.2f}  UDHR", [len(udhr[tid][k]) for k, _ in LANGS])
