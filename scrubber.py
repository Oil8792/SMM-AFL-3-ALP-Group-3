"""Comment parsing and anonymisation. Used by the collection code AND the demo, so both remove the same things."""
import html as html_lib
import re
from urllib.parse import unquote

EMAIL_RE   = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE   = re.compile(r"(?<!\d)(?:0[5789]0\d{8}|(?:\+?\d{1,3}[-\s])?\(?\d{2,4}\)?[-\s]\d{2,4}[-\s]\d{4})(?!\d)")
ADDRESS_RE = re.compile(r"〒\s?\d{3}-?\d{4}\S*")                   # postal codes and what follows them
PROFILE_RE = re.compile(r"(?:https?://)?(?:www\.|m\.)?(?:youtube\.com/(?:@|channel/|user/|c/)|(?:twitter|x|instagram|facebook|tiktok)\.com/)\S+", re.I)

def scrub(text, names=(), terms=()):
    text = EMAIL_RE.sub("[email]", text)
    text = PROFILE_RE.sub("[profile_link]", text)
    text = ADDRESS_RE.sub("[address]", text)
    text = PHONE_RE.sub("[phone]", text)
    for term in terms:                                                           # private names or addresses
        text = re.sub(re.escape(term), "[name]", text, flags=re.I)
    for name in sorted({n for n in names if n}, key=len, reverse=True):        # names can contain spaces
        text = re.sub("[@＠]" + re.escape(name), "@user ", text, flags=re.I)
    return re.sub(r"[@＠][\w.\-]+", "@user", text).strip()

ANCHOR_RE = re.compile(r'<a\s[^>]*?href="([^"]*)"[^>]*>(.*?)</a>', re.S | re.I)

def plain_text(s):
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    return html_lib.unescape(re.sub(r"<[^>]+>", "", s))

def parse_comment(snippet):
    """Plain text of a comment + its leading @mention, if any: (text, mentioned channel id, mentioned handle, mention label)."""
    html_text = snippet.get("textDisplay") or ""
    if not html_text:
        return snippet.get("textOriginal") or "", None, None, ""
    channel_id = handle = None
    label = ""
    m = ANCHOR_RE.match(html_text.lstrip())
    if m:
        lab = plain_text(m.group(2)).strip()
        if lab[:1] in ("@", "＠", "+"):                                          # a mention, not a timestamp or an ordinary link
            href = unquote(m.group(1))
            c, h = re.search(r"/channel/(UC[\w-]{22})", href), re.search(r"/@([^/?#]+)", href)
            channel_id = c.group(1) if c else None
            label = lab.lstrip("@＠+ ")
            handle = (h.group(1) if h else label).lower()
    return plain_text(html_text), channel_id, handle, label
