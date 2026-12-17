"""
Split the LaTeX source of a paper into section texts.

The sections contain the running text and the mathematics of the paper. Comments, the preamble, the title block, the
bibliography, figures, tables, algorithms, pictures, code listings, captions, graphics, page-style commands,
acknowledgements and the heading commands are removed. The appendix is returned as one text.
"""

import bisect
import re

from preprocess import clean_text

ENVIRONMENTS = """
    figure wrapfigure subfigure sidewaysfigure SCfigure floatingfigure marginfigure teaserfigure figwindow widefigure
    table wraptable subtable sidewaystable SCtable floatingtable margintable widetable tabular tabularx tabulary
    longtable supertabular xtabular mpsupertabular tabu longtabu threeparttable deluxetable planotable tablenotes
    algorithm algorithmic algorithm2e pseudocode codebox
    tikzpicture pgfpicture pspicture picture overpic circuitikz asy
    lstlisting minted verbatim Verbatim BVerbatim LVerbatim
    keywords keyword IEEEkeywords CCSXML IEEEbiography IEEEbiographynophoto
    acknowledgments acknowledgements acknowledgment acknowledgement ack acks
""".split()

# Commands and their numbers of arguments.
COMMANDS = {
    0: "maketitle tableofcontents noaffiliation IEEEpeerreviewmaketitle IEEEoverridecommandlockouts",
    1: """
        includegraphics epsfig psfig epsfbox epsffile plotone includepdf includesvg subfloat caption subcaption
        bibliographystyle acks
        title author address affiliation affil altaffiliation email thanks date institute keywords subjclass pacs PACS
        dedicatory curraddr urladdr titlerunning authorrunning IEEEauthorblockN IEEEauthorblockA ead cortext fntext
        tnotetext corref fnref tnoteref orcid homepage icmltitle icmltitlerunning icmlkeywords
        printAffiliationsAndNotice aistatstitle aistatsauthor aistatsaddress runningtitle runningauthor shorttitle
        shortauthors authornote ccsdesc received accepted revised correspondingauthor collaboration pagerange preprint
        slugcomment pubyear journal submitted setcopyright copyrightyear acmYear acmDOI acmISBN acmPrice acmBooktitle
        acmJournal acmVolume acmNumber acmArticle acmMonth
        lhead chead rhead lfoot cfoot rfoot fancyhead fancyfoot fancyhf pagestyle thispagestyle markright pagenumbering
    """,
    2: """
        plottwo subcaptionbox captionof markboth icmlauthor icmlaffiliation icmlcorrespondingauthor altaffiltext
        fancypagestyle
    """,
    3: "acmConference",
}
COMMANDS = {name: n for n, names in COMMANDS.items() for name in names.split()}


def alternatives(names):
    return "|".join(sorted(names, key=len, reverse=True))


END = r"(?![A-Za-z@])"
COMMENT = re.compile(r"(?m)^((?:[^\\%\n]|\\[^\n])*+)%.*")
BEGIN_DOCUMENT = re.compile(r"\\begin\s*\{document\}")
END_DOCUMENT = re.compile(r"\\end\s*\{document\}")
DEFINITION = re.compile(
    r"\\(?:[gex]?def|let|global|(?:re)?newcommand\*?|providecommand\*?|DeclareRobustCommand\*?|"
    r"(?:re)?newenvironment\*?|newif|let\s*\\[A-Za-z@]+\s*=?)\s*\{?\s*\Z"
)
DEFINED_NAME = re.compile(
    r"\\(?:[gex]?def|newcommand\*?|providecommand\*?|DeclareRobustCommand\*?)\s*\{?\s*\\([A-Za-z@]+)"
)
EXCLUDED = re.compile(r"\\excludecomment\s*\{\s*([A-Za-z@*]+)\s*\}")
CONDITIONAL = re.compile(r"\\(iffalse" + END + r"|if(?!f" + END + r")[A-Za-z@]*+(?!\s*\{)|(?:else|fi)" + END + ")")
BRACKET = re.compile(r"\\[{}\[\]\\]|[{}\[\]]")
SPACE = re.compile(r"\s*+")
HEADING = re.compile(r"\\(part|chapter|(?:sub){0,2}section|(?:sub)?paragraph)" + END + r"\s*\*?")
ENVIRONMENT = re.compile(r"\\(begin|end)\s*\{((?:" + alternatives(ENVIRONMENTS) + r")\*?)\}")
COMMAND = re.compile(r"\\(" + alternatives(COMMANDS) + ")" + END + r"\*?")
MARKER = re.compile(
    r"\\(?:begin|end)\s*\{(?:abstract\*?|appendix|appendices)\}"
    r"|\\(?:(?:end)?abstract|appendix|appendices)" + END + r"\*?"
    r"|\\(?:input|include|subfile)" + END + r"(?:\s*\{[^{}\n]*\}|[ \t]+[\w\-./]+)"
)
APPENDIX = re.compile(r"\\(?:appendix|appendices)" + END + r"|\\begin\s*\{(?:appendix|appendices)\}")
BIBLIOGRAPHY = re.compile(
    r"\\begin\s*\{(?:[A-Za-z]*thebibliography\*?|(?:the)?references|[A-Za-z]+bib)\}"
    r"|\\bibliography" + END + r"\s*\{|\\printbibliography" + END
)
BIBITEM = re.compile(r"(?m)^(?!.*\\(?:[gex]?def|let|newcommand|renewcommand)" + END + r").*\\bibitem" + END)
APPENDIX_TITLE = re.compile(
    r"\W*(?:(?:online|technical|mathematical|supplementary|supplemental|electronic|web|an?|the|"
    r"[A-Z0-9]{1,3}(?:\.[0-9]{1,2})?[.:)]?)\s+)?(?:appendix|appendices)(?![A-Za-z]|-[A-Za-z]{2})"
    r"|\W*supplementa(?:ry|l)\s+(?:online\s+)?(?:materials?|information|info|notes?|data|text|results|sections?|"
    r"proofs?|figures?|experiments?|details|analys[ie]s)\b"
    r"|\W*supporting\s+(?:online\s+)?(?:materials?|information|info|text)\b"
    r"|\W*(?:supplementa(?:ry|l)|supplement)\s*(?:[:.\-\u2013\u2014]|\Z)",
    re.I,
)
BIBLIOGRAPHY_TITLE = re.compile(
    r"\W*(?:references?(?:\s+and\s+notes)?|notes\s+and\s+references|bibliography|(?:literature|works)\s+cited|"
    r"cited\s+literature)\W*\Z",
    re.I,
)
ACKNOWLEDGEMENT_TITLE = re.compile(r"\W*ack[a-z]{4,10}ments?\b", re.I)
ACKNOWLEDGEMENT_COMMAND = re.compile(r"\\acknowledge?ments?" + END)
ACKNOWLEDGEMENT_PARAGRAPH = re.compile(
    r"(?:\A|\n[ \t]*\n)\s*((?:\\(?:noindent|medskip|bigskip|smallskip|par|indent)" + END + r"\s*|"
    r"\\vspace\*?\s*\{[^{}\n]*\}\s*|\\vskip\s*[-+\d.]+\s*[a-z]{2}\s*)*"
    r"(?:\{\s*)?(?:\\(?:small|footnotesize|scriptsize|bf|it|em|sc|sl|bfseries|itshape|scshape|textbf|textit|emph|"
    r"textsc|textsl|underline)" + END + r"\s*\{?\s*)*ack[a-z]{4,10}ments?\b)",
    re.I,
)
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


def strip_comments(text):
    return COMMENT.sub(r"\1", text.replace("\r\n", "\n").replace("\r", "\n"))


def is_defined_at(text, pos):
    """Whether the command at pos is being defined, as in \\renewcommand{\\section}."""
    return DEFINITION.search(text[max(0, pos - 60):pos]) is not None


def uses(pattern, text):
    return [m for m in pattern.finditer(text) if not is_defined_at(text, m.start())]


def cut(text, spans, start=0, end=None):
    """text[start:end] without the spans."""
    end = len(text) if end is None else end
    out = []
    for s, e in sorted(spans):
        if s >= end:
            break
        if e > start:
            out.append(text[start:max(s, start)])
            start = e
    return "".join(out) + text[start:end]


def comment_spans(text, names):
    """Comment environments and \\iffalse blocks."""
    spans, pos = [], 0
    begin = re.compile(r"\\begin\s*\{(" + "|".join(map(re.escape, ["comment", *names])) + r")\}")
    while m := begin.search(text, pos):
        end = re.compile(r"\\end\s*\{" + re.escape(m[1]) + r"\}").search(text, m.end())
        pos = end.end() if end else m.end()
        if end:
            spans.append((m.start(), pos))

    stack = []
    for m in uses(CONDITIONAL, text):
        if m[1] == "fi":
            if stack:
                name, start, other = stack.pop()
                if name == "iffalse":
                    spans += [(start, other), (m.start(), m.end())] if other else [(start, m.end())]
        elif m[1] == "else":
            if stack and stack[-1][2] is None:
                stack[-1][2] = m.end()
        else:
            stack.append([m[1], m.start(), None])
    return spans


def match_brackets(text):
    """Position of every { and [ -> position of the bracket that closes it."""
    close, stack, optional = {}, [], [[]]
    for m in BRACKET.finditer(text):
        token, pos = m[0], m.start()
        if token == "{":
            stack.append(pos)
            optional.append([])
        elif token == "}":
            if stack:
                close[stack.pop()] = pos
                optional.pop()
        elif token == "[":
            optional[-1].append(pos)
        elif token == "]":
            close.update({p: pos for p in optional[-1]})
            optional[-1] = []
    return close


def read_arguments(text, pos, n, close):
    """End of a command whose name ends at pos, and its [..] and n {..} arguments."""
    arguments, end = [], pos
    while len(arguments) < n:
        pos = SPACE.match(text, end).end()
        if text[pos:pos + 1] not in ("{", "[") or pos not in close:
            break
        if text[pos] == "{":
            arguments.append(text[pos + 1:close[pos]])
        end = close[pos] + 1
    return end, arguments


def clean_title(title):
    title = re.sub(r"\\(?:label|footnote|thanks|vspace|hspace)\*?\s*\{[^{}]*\}", "", title)
    title = re.sub(r"\\texorpdfstring\s*\{(?:[^{}]|\{[^{}]*\})*\}", "", title)
    title = re.sub(r"\\\\|~", " ", title)
    title = re.sub(r"\\([&%#_])", r"\1", title)
    parts = re.split(r"(\$[^$]*\$)", title)
    parts[::2] = [re.sub(r"\\[A-Za-z@]+\*?|[{}]", "", part) for part in parts[::2]]
    return clean_text("".join(parts))


def environment_spans(text):
    spans, stack = [], []
    for m in ENVIRONMENT.finditer(text):
        if m[1] == "begin":
            stack.append((m[2], m.start()))
        elif m[2] in [name for name, _ in stack]:
            while stack:
                name, start = stack.pop()
                if name == m[2]:
                    break
            if not stack:
                spans.append((start, m.end()))
    return spans


def split_sections(source):
    """LaTeX source of a paper -> ([(title, text) of every section], text of the appendix)."""
    source = strip_comments(source)
    begin = BEGIN_DOCUMENT.search(source)
    end = END_DOCUMENT.search(source, begin.end()) if begin else None
    body = source[begin.end() if begin else 0:end.start() if end else len(source)]
    body = cut(body, comment_spans(body, EXCLUDED.findall(source[:begin.start()] if begin else source)))
    close = match_brackets(body)
    spans = environment_spans(body)

    def removed(pos):
        return any(s <= pos < e for s, e in spans)

    headings = []
    for m in uses(HEADING, body):
        stop, arguments = read_arguments(body, m.end(), 1, close)
        if arguments and re.search(r"(?<!\\)#\d", arguments[0]):
            continue
        if not removed(m.start()) and (arguments or m[1] not in ("part", "chapter", "subparagraph")):
            headings.append((m.start(), stop, m[1], clean_title(arguments[0]) if arguments else None))
    sections = [h for h in headings if h[2] in ("section", "chapter") and h[3] is not None]
    starts = [h[0] for h in headings]
    section_starts = [h[0] for h in headings if h[2] in ("part", "section", "chapter")]

    def next_start(pos, positions):
        i = bisect.bisect_right(positions, pos)
        return positions[i] if i < len(positions) else len(body)

    def find(pattern, title_pattern):
        marks = [m.start() for m in uses(pattern, body) if not removed(m.start())]
        return sorted(marks + [h[0] for h in sections if title_pattern.match(h[3])])

    appendix = find(APPENDIX, APPENDIX_TITLE)[:1]
    bibliography = find(BIBLIOGRAPHY, BIBLIOGRAPHY_TITLE)
    if not bibliography:
        bibliography = [m.start() for m in uses(BIBITEM, body) if not removed(m.end() - 1)][:1]
    main_end = min(appendix + bibliography + [len(body)])

    own = set(DEFINED_NAME.findall(source))
    for m in uses(COMMAND, body):
        if m[1] not in own or m.start() < next_start(-1, section_starts):
            spans.append((m.start(), read_arguments(body, m.end(), COMMANDS[m[1]], close)[0]))
    for pos in bibliography:
        spans.append((pos, next_start(pos, sorted(section_starts + appendix))))
    for m in uses(ACKNOWLEDGEMENT_COMMAND, body):
        spans.append((m.start(), next_start(m.start(), starts)))
    for m in ACKNOWLEDGEMENT_PARAGRAPH.finditer(body):
        stop = PARAGRAPH_BREAK.search(body, m.end())
        spans.append((m.start(1), min(stop.start() if stop else len(body), next_start(m.start(1), starts))))
    for start, _, name, title in headings:
        if ACKNOWLEDGEMENT_TITLE.match(title or ""):
            spans.append((start, next_start(start, section_starts if name in ("section", "chapter") else starts)))

    spans = [(start, min(stop, main_end) if start < main_end else stop) for start, stop in spans]
    sections = [h for h in sections if h[0] < main_end and not removed(h[0])]
    spans += [(start, stop) for start, stop, _, _ in headings]
    spans += [m.span() for m in uses(MARKER, body)]

    bounds = [h[0] for h in sections] + [main_end]
    units = [("Text before the first section" if sections else "Whole paper", cut(body, spans, 0, bounds[0]))]
    units += [(h[3], cut(body, spans, start, stop)) for h, start, stop in zip(sections, bounds, bounds[1:])]
    units = [(title, clean_text(text)) for title, text in units]
    return [u for u in units if u[1]], clean_text(cut(body, spans, main_end))
