"""
Score whole papers with the LaTeX detector, from arXiv IDs or local LaTeX sources.

The .tex files of a paper are merged into one document and split into sections (see latex_sections.py). Every section is
split into 512-token windows with stride 256 and every window is classified. The output has one row per paper with the
number of windows, the fractions of AI-generated and AI-polished windows and the verdict, for the main text and for each
section.

Usage:
  python scripts/inference_arxiv.py \
    --config configs/latex.yaml \
    --checkpoint SnapJudge/three-class/latex \
    --papers 2101.01234 math/0601001 \
    --output papers.jsonl
"""

import argparse
import gzip
import io
import json
import os
import posixpath
import re
import tarfile
import time
import urllib.request

import yaml

from inference import classify, load_model, load_thresholds, score_texts
from latex_sections import BEGIN_DOCUMENT, END_DOCUMENT, split_sections, strip_comments

SOURCE_URL = "https://export.arxiv.org/e-print/{}"
DOWNLOAD_INTERVAL = 3  # seconds between two downloads, as arXiv asks
ARXIV_ID = re.compile(r"(?:\A|[/:])([a-z-]+(?:\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})(v\d+)?(?:\.pdf)?/?\Z")

INCLUDE = re.compile(
    r"\\(?:input|include|(?P<subfile>subfile))\s*\{(?P<file>[^{}\n]*)\}"
    r"|\\(?P<sub>sub)?(?:import|inputfrom|includefrom)\*?\s*\{(?P<folder>[^{}\n]*)\}\s*\{(?P<imported>[^{}\n]*)\}"
    r"|\\input[ \t]+(?P<bare>[\w\-./]+)"
)
DOCUMENT_CLASS = re.compile(r"\\document(?:class|style)\b\s*(?:\[[^\]]*\])?\s*(?:\{([^{}]*)\})?")
PLAIN_TEX_END = re.compile(r"(?m)\\bye\b|\\end\s*$|\\enddocument\b")
OTHER_DOCUMENT = re.compile(
    r"(?<![A-Za-z0-9])(?:(?i:supp|suppl|supplement|supplementary|supplemental|suppmat|supmat|responses?|reply|replies|"
    r"rebuttal|cover|coverletter|diff|bak|backup|old|archived?)(?![a-z0-9])|(?:SM|SI|SOM|ESM)(?![A-Za-z0-9]))"
    r"|(?i:guide|manual|readme|elsdoc|userdoc)[^/]*\Z"
)
OTHER_TITLE = re.compile(
    r"(?i)\\title\s*(?:\[[^\]]*\])?\s*\{[^{}]*(?:(?:supplementa(?:l|ry)|supporting)\s+(?:material|information|note)|"
    r"(?:response|reply|answer)s?\s+to|rebuttal|cover\s+letter|list\s+of\s+changes)"
)


def download(paper):
    request = urllib.request.Request(SOURCE_URL.format(paper), headers={"User-Agent": "arxiv-source/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def unpack(data):
    """arXiv source (.tar, .tar.gz or .gz) -> {path: text} of its .tex files and 00README."""
    while data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            members = {
                posixpath.normpath(m.name): tar.extractfile(m).read() for m in tar if m.isfile() and is_source(m.name)
            }
    except tarfile.ReadError:
        members = {} if data.startswith((b"%PDF", b"%!", b"<")) else {"main.tex": data}
    return {name: content.decode("utf-8", "ignore") for name, content in members.items()}


def is_source(name):
    return name.lower().endswith(".tex") or posixpath.basename(name).startswith("00README")


def read_folder(folder):
    files = {}
    for root, _, names in os.walk(folder):
        for name in filter(is_source, names):
            path = os.path.join(root, name)
            with open(path, encoding="utf-8", errors="ignore") as f:
                files[os.path.relpath(path, folder).replace(os.sep, "/")] = f.read()
    return files


def read_paper(paper):
    if os.path.isdir(paper):
        return read_folder(paper)
    if os.path.isfile(paper):
        with open(paper, "rb") as f:
            return unpack(f.read())
    time.sleep(DOWNLOAD_INTERVAL)
    return unpack(download(paper))


def find_include(files, match, current, root, folder):
    """Path of an included file and the folder that its own includes are relative to."""
    if match["folder"] is not None:
        base = (folder if folder is not None else posixpath.dirname(current)) if match["sub"] else root
        folder = posixpath.normpath(posixpath.join(base, match["folder"].strip()))
    name = (match["file"] or match["imported"] or match["bare"] or "").strip().strip('"')
    for base in (folder, root, posixpath.dirname(current), ""):
        for path in (name, name + ".tex"):
            path = posixpath.normpath(posixpath.join(base or "", path))
            if name and path in files:
                return path, folder
    return None, folder


def merge(files, name, root=None, folder=None, parents=(), subfile=False):
    """Text of a file with its included files inserted. An included complete document contributes its body."""
    text = files[name]
    root = posixpath.dirname(name) if root is None else root
    begin = BEGIN_DOCUMENT.search(text)
    if parents and begin and (subfile or DOCUMENT_CLASS.search(text)):
        end = END_DOCUMENT.search(text, begin.end())
        text = text[begin.end():end.start() if end else len(text)]

    def insert(match):
        path, base = find_include(files, match, name, root, folder)
        if path is None or path == name or path in parents:
            return match[0]
        return merge(files, path, root, base, (*parents, name), match["subfile"] is not None)

    return INCLUDE.sub(insert, text)


def readme_main(files):
    """Main file named in arXiv's 00README."""
    for name, text in files.items():
        if not posixpath.basename(name).startswith("00README"):
            continue
        if name.endswith((".json", ".yaml", ".yml")):
            sources = (yaml.safe_load(text) or {}).get("sources") or []
            named = [s.get("filename") for s in sources if s.get("usage") == "toplevel"]
        else:
            named = re.findall(r"(?m)^\s*(\S+)\s+toplevelfile\s*$", text)
        for main in named:
            if main in files:
                return main
    return None


def find_main(files):
    """The main file named by arXiv, otherwise the largest complete document that no other file includes."""
    main = readme_main(files)
    if main:
        return main
    files = {name: text for name, text in files.items() if name.lower().endswith(".tex")}
    code = {name: strip_comments(text) for name, text in files.items()}
    if not files:
        raise ValueError("no LaTeX source")
    included = {
        find_include(files, match, name, posixpath.dirname(name), None)[0]
        for name, text in code.items()
        for match in INCLUDE.finditer(text)
    }
    names = [n for n in files if n not in included] or list(files)
    document_class = {n: DOCUMENT_CLASS.search(code[n]) for n in names}

    def keep(condition):
        return [n for n in names if condition(n)] or names

    names = (
        [n for n in names if document_class[n] and BEGIN_DOCUMENT.search(code[n])]
        or [n for n in names if document_class[n]]
        or [n for n in names if PLAIN_TEX_END.search(code[n])]
        or names
    )
    names = keep(lambda n: not document_class[n] or document_class[n][1] not in ("standalone", "subfiles", "letter"))
    names = keep(lambda n: not OTHER_DOCUMENT.search(n[:-4]) and not OTHER_TITLE.search(code[n]))
    names = keep(lambda n: n.count("/") == min(x.count("/") for x in names))
    names = keep(lambda n: posixpath.basename(n) in ("ms.tex", "main.tex"))
    return max(names, key=lambda n: (len(merge(files, n)), n))


def paper_sections(files):
    """{path: text} of a paper -> ([(title, text) of every section], text of the appendix)."""
    main = find_main(files)
    sections, appendix = split_sections(merge({name: strip_comments(text) for name, text in files.items()}, main))
    if not sections:
        raise ValueError("no text")
    return sections, appendix


def verdict(generated, polished, windows):
    kinds = [kind for kind, n in (("AI-generated", generated), ("AI-polished", polished)) if n]
    if not kinds:
        return "Human-written"
    text = " and ".join(kinds)
    return text if generated + polished == windows else f"Contains {text} text"


def summarize(scores, thresholds):
    """Window scores -> number of windows, fractions of AI-generated and AI-polished windows, and verdict."""
    classes = [classify([s], thresholds) for s in scores]
    n, generated, polished = len(classes), classes.count("generated"), classes.count("polished")
    return {
        "verdict": verdict(generated, polished, n),
        "windows": n,
        "generated_fraction": generated / n,
        "polished_fraction": polished / n,
    }


def score_paper(sections, appendix, model, tokenizer, cfg, thresholds):
    texts = [text for _, text in sections] + ([appendix] if appendix else [])
    scores = score_texts(model, tokenizer, texts, cfg)
    rows = [
        {"title": title, **summarize(s, thresholds), "window_scores": s} for (title, _), s in zip(sections, scores)
    ]
    result = {**summarize(sum(scores[:len(sections)], []), thresholds), "sections": rows}
    if appendix:
        result["appendix"] = {**summarize(scores[-1], thresholds), "window_scores": scores[-1]}
    return result


def list_papers(values):
    """arXiv IDs or links and local sources. A .txt file has one of them per line."""
    papers = []
    for value in values:
        if value.endswith(".txt"):
            with open(value) as f:
                papers += list_papers(f.read().splitlines())
        elif os.path.exists(value):
            papers.append(value)
        else:
            match = ARXIV_ID.search(value)
            if not match:
                raise ValueError(f"Not an arXiv ID or a local source: {value}")
            papers.append(match[1] + (match[2] or ""))
    return papers


def main():
    parser = argparse.ArgumentParser(description="Score whole papers with the LaTeX detector")
    parser.add_argument("--config", required=True, help="configs/latex.yaml")
    parser.add_argument("--checkpoint", required=True, help="Trained adapter and thresholds.json (local directory)")
    parser.add_argument("--papers", required=True, nargs="+", help="arXiv IDs, local sources or a .txt file of them")
    parser.add_argument("--appendix", action="store_true", help="Also score the appendix")
    parser.add_argument("--fpr", default="0.005%", choices=["0.1%", "0.05%", "0.01%", "0.005%", "0.001%"])
    parser.add_argument("--polished_fpr", default="0.1%", choices=["1%", "0.1%"])
    parser.add_argument("--output", required=True, help="Output file (.jsonl)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    thresholds = load_thresholds(os.path.join(args.checkpoint, "thresholds.json"), args.fpr, args.polished_fpr)
    papers = list_papers(args.papers)
    model, tokenizer = load_model(cfg, args.checkpoint)
    with open(args.output, "w") as f:
        for paper in papers:
            try:
                sections, appendix = paper_sections(read_paper(paper))
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
            else:
                result = score_paper(sections, appendix if args.appendix else "", model, tokenizer, cfg, thresholds)
            f.write(json.dumps({"paper": paper, **result}, ensure_ascii=False) + "\n")
            f.flush()
    print(f"Scored {len(papers)} papers. Saved to {args.output}")


if __name__ == "__main__":
    main()
