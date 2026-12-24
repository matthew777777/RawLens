#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Collects the app's English UI text into app/src/main/assets/i18n/en.json.

  tools/i18n/extract.py           rewrite en.json (kept values stay, order = screen order)
  tools/i18n/extract.py --check   change nothing; exit 1 when en.json is out of date
  tools/i18n/extract.py --status  what each language file misses or got wrong
  tools/i18n/extract.py --list    print "file:line<TAB>key" for every entry

The app keeps its labels as inline Kotlin literals, so this reads the sources and layouts.
A "${...}" in a literal becomes {0}, {1}, ... See tools/i18n/README.md.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "app/src/main/java/com/matthew/rawlens"
LAYOUTS = ROOT / "app/src/main/res/layout"
OUT = ROOT / "app/src/main/assets/i18n/en.json"
RULES = json.loads((Path(__file__).parent / "rules.json").read_text())

IDENT = re.compile(r"[A-Za-z_][\w.]*$")


def skip_comment(s, i):
    if s.startswith("//", i):
        j = s.find("\n", i)
        return len(s) if j < 0 else j
    if s.startswith("/*", i):
        depth, i = 1, i + 2
        while i < len(s) and depth:
            if s.startswith("/*", i): depth += 1; i += 2
            elif s.startswith("*/", i): depth -= 1; i += 2
            else: i += 1
        return i
    return i


def skip_char(s, i):
    j = i + 1
    while s[j] != "'":
        j += 2 if s[j] == "\\" else 1
    return j + 1


ESC = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "$": "$", "'": "'", "r": "\r", "b": "\b"}


class Scanner:
    """Finds string expressions: literals joined with +, templates turned into None parts."""

    def __init__(self, text):
        self.s, self.found = text, []

    def literal(self, i, ctx):
        s, parts, buf = self.s, [], ""
        raw = s.startswith('"""', i)
        i += 3 if raw else 1
        while True:
            c = s[i]
            if raw and s.startswith('"""', i):
                i += 3
                while s.startswith('"', i): buf += '"'; i += 1
                break
            if not raw and c == '"':
                i += 1
                break
            if not raw and c == "\\":
                if s[i + 1] == "u": buf += chr(int(s[i + 2:i + 6], 16)); i += 6
                else: buf += ESC[s[i + 1]]; i += 2
                continue
            if c == "$" and s[i + 1] == "{":
                if buf: parts.append(buf); buf = ""
                parts.append(None)
                i = self.code(i + 2, "}", ctx)
                continue
            m = re.compile(r"\$[A-Za-z_]\w*").match(s, i) if c == "$" else None
            if m:
                if buf: parts.append(buf); buf = ""
                parts.append(None)
                i = m.end()
                continue
            buf += c
            i += 1
        if buf: parts.append(buf)
        return parts, i

    def blank(self, i):
        while i < len(self.s):
            j = skip_comment(self.s, i)
            if j == i and not self.s[i].isspace(): return i
            i = j if j != i else i + 1
        return i

    def operand(self, i, ctx):
        """A non-literal operand after +; ends at a top-level , ) } + ; or a finished line."""
        s, depth = self.s, 0
        start = i
        while i < len(s):
            j = skip_comment(s, i)
            if j != i: i = j; continue
            c = s[i]
            if c == '"': i = self.expression(i, ctx, False); continue
            if c == "'": i = skip_char(s, i); continue
            if c in "([{": depth += 1
            elif c in ")]}":
                if depth == 0: return i
                depth -= 1
            elif depth == 0 and c in ",;+" : return i
            elif depth == 0 and c == "\n":
                nxt = self.blank(i)
                line = s[start:i].rstrip()
                if not (s.startswith("else", nxt) or s[nxt] in ".?" or line.endswith((")", "else", "->")) and
                        s[start:start + 2] == "if" and s[nxt] == '"'):
                    return i
            i += 1
        return i

    def expression(self, i, ctx, lead):
        at = i
        parts, i = self.literal(i, ctx)
        if lead: parts.insert(0, None)
        while True:
            j = self.blank(i)
            if self.s[j:j + 1] != "+" or self.s[j + 1:j + 2] in ("+", "="): break
            k = self.blank(j + 1)
            if self.s[k] == '"':
                more, i = self.literal(k, ctx)
                parts += more
            else:
                parts.append(None)
                i = self.operand(k, ctx)
        self.found.append((at, parts, list(ctx)))
        return i

    def code(self, i, end, ctx):
        s, stack, base = self.s, [], len(ctx)
        while i < len(s):
            j = skip_comment(s, i)
            if j != i: i = j; continue
            c = s[i]
            if c == '"':
                before = s[max(0, i - 200):i].rstrip()
                i = self.expression(i, ctx, before.endswith("+") and not before.endswith("++"))
                continue
            if c == "'": i = skip_char(s, i); continue
            if c == "`": i = s.index("`", i + 1) + 1; continue
            if c in "([{":
                m = IDENT.search(s[max(0, i - 80):i].rstrip())
                stack.append(c)
                ctx.append((m.group(0) if m else "") if c == "(" else "[" if c == "[" else "")
            elif c in ")]}":
                if not stack:
                    if c == end: del ctx[base:]; return i + 1
                else: stack.pop(); ctx.pop()
            i += 1
        return i


def key_of(parts):
    out, n = "", 0
    for p in parts:
        if p is None:
            if out.endswith("}") and re.search(r"\{\d+\}$", out): continue
            out += "{%d}" % n
            n += 1
        else: out += p
    # String.format values are filled in at runtime too.
    return renumber(FORMAT.sub("{0}", out))


FORMAT = re.compile(r"%(?:\d\$)?[-+0]?\d*(?:\.\d+)?[dfs]")
WORD = re.compile(r"[A-Za-z][\w+&.-]*\w[+]?")
PLACE = re.compile(r"\{\d+\}")


def renumber(key):
    n = iter(range(99))
    return PLACE.sub(lambda _: "{%d}" % next(n), re.sub(r"(\{\d+\})+", "{0}", key))


ROW = re.compile(r"^([^.:\n]{2,48}): (.+)$", re.S)


def pieces(key):
    """The same cuts Localization.kt makes: lines, bullets, then a short "Title: value"."""
    for line in key.split("\n"):
        for part in line.split(" • "):
            part = part.strip()
            m = ROW.match(part)
            if m and len(m.group(2)) <= 60 and not part.endswith(".") and "(" not in m.group(1) and not m.group(1).startswith("{"):
                yield m.group(1).strip()
                yield m.group(2).strip()
            elif part: yield part


def wanted(part):
    bare = PLACE.sub(" ", part)
    words = WORD.findall(bare)
    if not words: return False
    if part.lower() in KEEP: return True
    if part in RULES["ignore"]: return False
    if any(re.search(p, part) for p in RULES["ignorePatterns"]): return False
    if all(w.lower() in TERMS for w in words): return False
    return True


TERMS = {t.lower() for t in RULES["terms"]}
KEEP = {t.lower() for t in RULES["alwaysKeep"]}
SKIP_CALLS = re.compile(RULES["skipCalls"])
CODE = re.compile(r"^(?:[a-z][\w]*|[\w-]+(?:[._/:-][\w{}]+)+|[A-Z0-9]+_[A-Z0-9_]+|[a-z]+[A-Z]\w*)$")


def from_kotlin(path):
    text = path.read_text()
    scan = Scanner(text)
    scan.code(0, "", [])
    for at, parts, ctx in sorted(scan.found, key=lambda f: f[0]):
        if any(SKIP_CALLS.search(c) for c in ctx[-3:] if c): continue
        line_start = text.rfind("\n", 0, at) + 1
        before = text[line_start:at]
        if re.search(RULES["skipLines"], before): continue
        key = key_of(parts)
        only = RULES["only"].get(path.name)
        if only and not re.search(only, key): continue
        if CODE.match(key): continue
        yield text.count("\n", 0, at) + 1, key


def from_layout(path):
    import html
    text = path.read_text()
    for m in re.finditer(r'android:(?:text|contentDescription|hint)="([^"@]*)"', text):
        yield text.count("\n", 0, m.start()) + 1, html.unescape(m.group(1)).replace("\\n", "\n")


def collect():
    seen, where = {}, []
    files = [LAYOUTS / f for f in ("activity_welcome.xml", "activity_main.xml")]
    files += [next(SRC.rglob(f)) for f in RULES["files"]]
    for path in files:
        rows = from_layout(path) if path.suffix == ".xml" else from_kotlin(path)
        for line, key in rows:
            for part in pieces(key):
                part = renumber(re.sub(r"\s+", " ", part))
                if not wanted(part): continue
                low = part.lower()
                where.append((path.name, line, part))
                # "OFF" and "Off" are one entry; the mixed-case spelling is the key.
                if low not in seen or (seen[low].isupper() and not part.isupper()): seen[low] = part
    return list(seen.values()), where


def status(keys):
    """Per language: untranslated keys, keys the app no longer has, values with wrong {n}."""
    bad = 0
    for path in sorted(OUT.parent.glob("*.json")):
        if path == OUT: continue
        data = json.loads(path.read_text())
        missing = [k for k in keys if not data.get(k) or data[k] == k]
        stale = [k for k in data if k not in keys]
        wrong = [k for k, v in data.items() if v and set(PLACE.findall(k)) != set(PLACE.findall(v))]
        print(f"{path.name}: {len(keys) - len(missing)}/{len(keys)} translated, "
              f"{len(stale)} no longer used, {len(wrong)} with wrong {{n}}")
        for k in wrong: print("  wrong {n}:", k)
        bad += len(wrong)
    return 1 if bad else 0


def main():
    keys, where = collect()
    if "--list" in sys.argv:
        for f, l, k in where: print(f"{f}:{l}\t{k}")
        return 0
    if "--status" in sys.argv: return status(keys)
    text = json.dumps({k: k for k in keys}, ensure_ascii=False, indent=1) + "\n"
    if "--check" in sys.argv:
        same = OUT.exists() and OUT.read_text() == text
        print("en.json is up to date" if same else "en.json is out of date: run tools/i18n/extract.py")
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"{len(keys)} strings -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
