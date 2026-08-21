import obsidian_linker as o
import re

vp = o.Path(r"C:\Users\Adrian\Desktop\Life\Education").resolve()
rel = r"Grade 9\9FIL\1 Term\1.001 Lalaki sa dilim.md"
print("is_book (should be False):", o.is_book_note(vp, rel))

np = o.scan_vault(vp, [], None)
o.scan_sibling_media(vp, np)
mt = {o.Path(p).stem.lower() for p in np if o.is_book_note(vp, p)}
print("sana in media_titles:", "sana" in mt)

f = vp / rel
c = f.read_text(encoding="utf-8")
print("has [[Sana link:", "[[Sana" in c)

wr = re.compile(r"\[\[([^\]]+)\]\]")

def _replace(m):
    inner = m.group(1)
    target = inner.split("|", 1)[0].strip()
    if target.lower() in mt:
        return inner.split("|", 1)[1].strip() if "|" in inner else target
    return m.group(0)

new = wr.sub(_replace, c)
print("changed:", new != c)
idx = c.find("[[Sana")
print("BEFORE:", c[idx-40:idx+20])
print("AFTER :", new[idx-40:idx+20])
