"""Text clean-up for the Capricorn voice: written text in, easy-to-read-aloud text out.

    normalize(text, lang) -> str        lang is "en", "ja" or "zh"

Used on the training text and in the app, so the rules are fixed, plain and give the same answer every time:
no digit is ever left, only the punctuation of the project's lines is left, and a second pass changes nothing.
Standard library only (re, unicodedata). Every rule is a table or a short regular expression, to make porting easy.

Choices that hold everywhere
  en  money in full (twelve dollars and fifty cents); no "and" inside numbers (three hundred six); 0 is "oh" in clock
      times, years and room numbers, "zero" in codes and phone numbers; letters are spaced capitals (U S B, six P M).
  zh  两 before measure words, 百 at the front, 千, 万 and 亿; a code or phone "1" is 一 (see ZH_CODE_ONE); years digit by digit.
  ja  a kanji numeral left in the output always has its plain reading (四 よん, 七 なな, 九 きゅう, 十 じゅう ...).
      Anything read differently is written in hiragana, whether the source had digits or kanji.
"""
import re
import unicodedata

ZH_CODE_ONE = "一"      # set to "幺" for the radio-style reading of 1 in codes and phone numbers

# ====================================================================================================================
# Shared first step: one way of writing each symbol
# ====================================================================================================================
_ELLIPSIS = "\ue000"    # private stand-in, so that the width clean-up does not turn … into three dots
_SENT = "\x01"          # marks "a sentence starts here with a number", so English can use a capital

_CHARMAP = {ord(a): b for a, b in {
    "…": _ELLIPSIS, "‥": _ELLIPSIS, "⋯": _ELLIPSIS, "’": "'", "‘": "'", "‛": "'", "′": "'", "`": "'", "´": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"', "‐": "-", "‑": "-", "‒": "-", "―": "—", "─": "—", "━": "—",
    "−": "-", "〜": "~", "∼": "~", "²": "^2", "³": "^3", "№": "No. ", "㎡": "m^2", "㎢": "km^2", "∶": ":", "⁄": "/", "∕": "/",
    "\u200b": "", "\u200c": "", "\u200d": "", "\u2060": "", "\ufeff": "", "\u00ad": "", "\ufe0f": "", "\ufe0e": "", "\u20e3": "",
    "\ue001": "", "\x01": "", "✕": "×", "✖": "×", "➕": "+", "➗": "÷", "﹣": "-", "゠": "=",
}.items()}
_VULGAR = re.compile(r"(?<=[0-9０-９])(?=[¼-¾⅐-⅞])")
_ODD_DIGIT = re.compile(r"[^\D0-9]")
_HOST = r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}"
_URL = re.compile(r"(?:(?:https?://|ftp://|www\.)|(?<![A-Za-z0-9@./])" + _HOST + r"/(?=[A-Za-z0-9]))[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+", re.I)
_URL_SIMPLE = re.compile(r"(?:https?://)?(?:www\.)?(" + _HOST + r")/?$", re.I)
_TLD = ("com|org|net|edu|gov|info|biz|io|ai|app|dev|me|tv|co|uk|jp|cn|de|fr|us|ca|"
        "pdf|txt|jpg|jpeg|png|gif|doc|docx|xls|xlsx|ppt|pptx|zip|csv|html|mp3|mp4|wav|exe|py|js|json")
_EMAIL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*@" + _HOST)
_DOMAIN = re.compile(r"(?<![A-Za-z0-9@.])[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9-]+)*\.(?:" + _TLD + r")(?![A-Za-z0-9])")
_FACES = re.compile(r"(?:(?<=\s)|^)(?:[:;=8][-']?[()DPpOo/\\|3*]|[xX]D|<3|</3|\^_*\^|[TQ]_+[TQ]|>_+<|-_+-|o_O|O_o)(?=\s|$|[.,!?])")
_KAOMOJI = re.compile(r"\((?=[^()]*[^\w\s()'\",.!?、。:;/&%$€£¥+=*#@~-])[^()A-Za-z0-9]{2,14}\)")
_NEWLINE = re.compile(r"\s*[\r\n\u2028\u2029]+\s*")
_BULLET = re.compile(r"(?:^|(?<=\n))\s*(?:[-*•‣◦·・●○■□▪◆◇▶►]|#{1,6})\s+")
_ASCII = re.compile(r"[\x20-\x7e]*\Z")


def _first(text, lang):
    """Width, quotes, dashes, line breaks, links and faces."""
    if not _ASCII.match(text):
        text = _VULGAR.sub(" ", text).translate(_CHARMAP)
        text = unicodedata.normalize("NFKC", text).translate(_CHARMAP)
        text = _ODD_DIGIT.sub(lambda m: str(unicodedata.decimal(m.group())), text)
    else:
        text = text.replace("`", "'") if "`" in text else text
    if "\n" in text or "\r" in text or "\u2028" in text or "\u2029" in text:
        text = _BULLET.sub("", text.strip())
        stop = ". " if lang == "en" else "。"
        text = _NEWLINE.sub(lambda m: " " if m.start() and m.string[m.start() - 1] in ".,!?;:。、…~" + _ELLIPSIS else stop, text)
    elif text[:1] in "-*•‣◦·・●○■□▪◆◇▶►#":
        text = _BULLET.sub("", text)
    if "/" in text or "www." in text or "WWW." in text: text = _URL.sub(lambda m: _link(m, lang), text)
    if "@" in text: text = _EMAIL.sub(lambda m: _address(m.group(), lang), text)
    if "." in text: text = _DOMAIN.sub(lambda m: _address(m.group(), lang) if re.search(r"[A-Za-z]", m.group().rsplit(".", 1)[0]) else m.group(), text)
    if "(" in text: text = _KAOMOJI.sub(" ", text)
    return _FACES.sub(" ", text)


def _link(m, lang):
    url = m.group(); tail = ""
    while url and url[-1] in ".,!?;:)'": tail = url[-1] + tail; url = url[:-1]
    s = _URL_SIMPLE.match(url)
    if s: return _address(s.group(1), lang) + tail
    before = m.string[max(0, m.start() - 12):m.start()].lower()
    if re.search({"en": r"\b(?:link|here|url|site|website|page)\s*:?\s*$", "zh": r"(?:链接|网址|地址|这里)\s*[::]?\s*$", "ja": r"(?:リンク|こちら|サイト|URL|url)\s*[::]?\s*$"}[lang], before): return tail
    return {"en": "the link", "zh": "链接", "ja": "リンク"}[lang] + tail


def _address(s, lang):
    """ana.lee@example.com -> ana dot lee at example dot com"""
    dot, at, us, dash = {"en": ("dot", "at", "underscore", "dash"), "zh": ("点", "at", "下划线", "杠"), "ja": ("ドット", "アット", "アンダーバー", "ハイフン")}[lang]
    s = re.sub(r"\.", f" {dot} ", s).replace("@", f" {at} ").replace("_", f" {us} ")
    if lang == "en": s = re.sub(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", " ", s)
    s = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", f" {dash} ", s).replace("+", " plus " if lang == "en" else " + ")
    return re.sub(r"\b(?:pdf|txt|jpg|png|csv|html|mp3|mp4)\b", lambda m: m.group().upper(), s)


_SPACED_DIGITS = re.compile(r"(?<![0-9.,:/-])(?<![0-9] )[0-9](?: [0-9]){2,}(?![0-9]|[.,:/][0-9])")
_N = r"(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)(?:\.[0-9]+)?"       # 2,600   12.50   407216
_COMMON_DEN = {2, 3, 4, 5, 6, 8, 10, 16}


def _date_ok(m, d): return 1 <= m <= 12 and 1 <= d <= 31
def _full_year(y): return y if len(y) == 4 else ("19" if int(y) >= 50 else "20") + y


# ====================================================================================================================
# English
# ====================================================================================================================
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_BIG = ((10 ** 15, "quadrillion"), (10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"))
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def _en_digits(s): return " ".join(_ONES[int(c)] for c in s if c.isdigit())


def _en_int(n):
    if n < 20: return _ONES[n]
    if n < 100: return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    if n < 1000: return _ONES[n // 100] + " hundred" + (" " + _en_int(n % 100) if n % 100 else "")
    for v, w in _BIG:
        if n >= v: return _en_int(n // v) + " " + w + (" " + _en_int(n % v) if n % v else "")


def _en_num(s):
    """Any plain number: 2,600  3.8  0.05  007"""
    s = s.replace(",", "")
    if s.startswith("-"): return "minus " + _en_num(s[1:])
    a, _, b = s.partition(".")
    if len(a) > 1 and a[0] == "0" or len(a) > 18: w = _en_digits(a)
    else: w = _en_int(int(a or 0))
    return w + (" point " + _en_digits(b) if b else "")


def _en_ord(n):
    w = _en_int(n); i = max(w.rfind(" "), w.rfind("-")) + 1; last = w[i:]
    return w[:i] + (_ORD.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th"))


def _en_pair(n):
    """Two digits after a year or room number: 06 -> oh six"""
    return "oh " + _ONES[n] if n < 10 else _en_int(n)


def _en_year(n):
    if 1100 <= n <= 1999 or 2010 <= n <= 2099: return _en_int(n // 100) + (" " + _en_pair(n % 100) if n % 100 else " hundred")
    return _en_int(n)


def _en_room(s):
    """306 -> three oh six, 218 -> two eighteen, 1204 -> twelve oh four"""
    n = int(s)
    if s[0] == "0" or len(s) > 4: return _en_digits(s)
    if len(s) < 3 or n % 1000 == 0: return _en_int(n)
    return _en_int(n // 100) + (" " + _en_pair(n % 100) if n % 100 else " hundred")


_MON = {m[:3].lower(): m for m in "January February March April May June July August September October November December".split()}
_MONTHS = list(_MON.values())
_MON_RE = (r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
_DAY = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday", "sat": "Saturday", "sun": "Sunday"}
_CUR = {"$": ("dollar", "dollars", "cent", "cents"), "€": ("euro", "euros", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence"),
        "¥": ("yen", "yen", "", ""), "円": ("yen", "yen", "", ""), "元": ("yuan", "yuan", "", ""), "₩": ("won", "won", "", ""), "₹": ("rupee", "rupees", "paisa", "paise")}
_SCALE = {"k": "thousand", "m": "million", "b": "billion", "bn": "billion", "thousand": "thousand", "million": "million", "billion": "billion", "trillion": "trillion"}
_EN_UNIT = {
    "km/h": "kilometers per hour", "kph": "kilometers per hour", "kmh": "kilometers per hour", "mph": "miles per hour", "m/s": "meters per second",
    "km^2": "square kilometers", "m^2": "square meters", "cm^2": "square centimeters", "m^3": "cubic meters", "sq ft": "square feet",
    "km": "kilometers", "cm": "centimeters", "mm": "millimeters", "m": "meters", "kg": "kilograms", "kgs": "kilograms", "mg": "milligrams", "g": "grams",
    "ml": "milliliters", "mL": "milliliters", "cl": "centiliters", "l": "liters", "L": "liters", "lb": "pounds", "lbs": "pounds", "oz": "ounces",
    "ft": "feet", "yd": "yards", "mi": "miles", "tbsp": "tablespoons", "tsp": "teaspoons", "min": "minutes", "mins": "minutes", "sec": "seconds",
    "secs": "seconds", "s": "seconds", "ms": "milliseconds", "h": "hours", "hr": "hours", "hrs": "hours", "yr": "years", "yrs": "years",
    "KB": "kilobytes", "kB": "kilobytes", "MB": "megabytes", "GB": "gigabytes", "TB": "terabytes", "Mbps": "megabits per second", "Gbps": "gigabits per second",
    "kWh": "kilowatt hours", "kW": "kilowatts", "W": "watts", "V": "volts", "mAh": "milliamp hours", "Hz": "hertz", "kHz": "kilohertz", "MHz": "megahertz",
    "GHz": "gigahertz", "dB": "decibels", "kcal": "kilocalories", "cal": "calories", "px": "pixels", "fps": "frames per second", "MP": "megapixels", "¢": "cents", "‰": "per thousand"}
_ONE_UNIT = {"feet": "foot", "square feet": "square foot", "hertz": "hertz", "per thousand": "per thousand"}
_EN_LETTERS = set("""TV PC USB USA UK EU UN UAE GPS PDF ATM CEO CFO CTO COO FAQ DIY VIP AI UI UX API URL IP ISP LED LCD OLED HDMI CCTV DVD CD VCR EV UV UFO
    FBI CIA IRS NBA NFL NHL MLB BBC CNN ABC NBC CBS HBO MTV NYC LA DC SUV AC HR PR PE GPA PHD MBA BA ID ETA FYI BTW LOL OMG DM PM AM RSVP SOS IQ EQ IOU ICU ER
    HIV DNA RNA MRI CPR EKG HTML CSS SQL SSD HDD CPU GPU AR VR XR iOS OS PS IV BMW KFC UPS IBM AOL MIT UCLA NYU USC OCD ADHD PTSD ASMR EDM DJ MC RPG FPS GMO
    IVF OB AAA ASAP TBA TBD AKA EOD BBQ EMT EMS UPC USPS ISBN IPA NGO HOA SMS SNS IT US AMA AMD ESL ESPN UTC GMT EST EDT PST PDT CST CDT""".split())
_EN_SHOUT = set("HM HMM HMMM MM MMM MHM SH SHH SHHH PSST PST PFFT PFT BRR BRRR GRR GRRR TSK ZZZ ZZ NTH MR MRS MS DR ST JR SR LTD VS HRS MIN CMON".split())
_EN_AMBIGUOUS = {"IT", "US", "AM", "PM", "LA", "BA", "PE", "OS", "PS", "AR", "ER", "OB", "MC", "ID", "AMA", "ABC", "AC"}
_EN_ABBR = [
    (r"\bMr\.?(?= )", "Mister"), (r"\bMrs\.?(?= )", "Missus"), (r"\bMs\.(?= )", "Miz"), (r"\bProf\.(?= ?[A-Z])", "Professor"), (r"\bJr\.", "Junior"), (r"\bSr\.", "Senior"),
    (r"\bGen\.(?= [A-Z])", "General"), (r"\bCapt\.(?= [A-Z])", "Captain"), (r"\bSgt\.(?= [A-Z])", "Sergeant"), (r"\bLt\.(?= [A-Z])", "Lieutenant"), (r"\bRev\.(?= [A-Z])", "Reverend"),
    (r"\bMt\.(?= [A-Z])", "Mount"), (r"\bFt\.(?= [A-Z])", "Fort"), (r"\b[Ee]\. ?g\.,?", "for example"), (r"\b[Ii]\. ?e\.,?", "that is"),
    (r"\bvs\b\.?|\b(?<=[0-9A-Za-z] )v\.(?= )", "versus"), (r"\betc\b\.?", "et cetera"), (r"\bapprox\.", "approximately"), (r"\b[Aa]pt\.", "apartment"), (r"\bAve\.", "Avenue"),
    (r"\bBlvd\b\.?", "Boulevard"), (r"\bRd\.", "Road"), (r"\bHwy\b\.?", "Highway"), (r"\bRte\b\.?", "Route"), (r"\b[Dd]ept\.", "department"), (r"\bInc\.", "Incorporated"), (r"\bLtd\b\.?", "Limited"),
    (r"\bCorp\.", "Corporation"), (r"\b[Tt]el\.(?= ?[0-9(+:])", "telephone"), (r"\b[Ee]xt\.(?= ?[0-9])", "extension"), (r"\b[Vv]ol\.(?= ?[0-9])", "volume"), (r"\b[Ff]igs?\.(?= ?[0-9])", "figure"),
    (r"\b[Cc]h\.(?= ?[0-9])", "chapter"), (r"\bpp\. ?(?=[0-9])", "pages "), (r"\bp\. ?(?=[0-9])", "page "), (r"\bNos?\. ?(?=[0-9])|(?<=(?:bus|age|oom|der|tem|lot|del|ion|ack|ice|ase|ket|ght|art) )nos?\. ?(?=[0-9])", "number "), (r"\bw/o\b", "without"), (r"\bw/ ?(?=[A-Za-z0-9])", "with "),
    (r"\bb/c\b", "because"), (r"\ba\.k\.a\.", "also known as"), (r"\bPh\. ?D\.?", "P H D"), (r"\b[Oo]\.?[Kk]\b\.?(?!-)", None), (r"\bmax\.(?= )", "maximum"), (r"\bmin\.(?= [a-z])", "minimum"),
    (r"\bavg\.", "average"), (r"\best\. (?=[0-9])", "established "), (r"\bc\. ?(?=[0-9]{4})", "around "), (r"\bWWII\b|\bWW2\b", "World War Two"), (r"\bWWI\b|\bWW1\b", "World War One"), (r"\bCOVID\b", "Covid"), (r"\bWi-Fi\b|\bWIFI\b", "WiFi")]
_EN_ABBR_RE = re.compile("|".join(f"({p})" for p, _ in _EN_ABBR))
_EN_ABBR_HINT = re.compile(r"\.(?=[ ,;:)?!0-9A-Za-z])|\b(?:Mr|Mrs|vs|etc|Blvd|Hwy|Rte|Ltd|w/|b/c|WWI|WWII|WW1|WW2|COVID|WIFI|Wi-Fi|[Oo][Kk])\b|/|\.$")
_NOT_NAME = set("At In On The From To Near By Visit Is Was And Or Of For Our My Your His Her Their Go See Take Dear If When With Around Past Via That This".split())


def _keep_stop(m, word):
    """An abbreviation's own full stop also ends the sentence when nothing, or a new sentence, follows it."""
    if not m.group().endswith("."): return word
    rest = m.string[m.end():]
    return word + "." if not rest.strip() or re.match(r"\s+[A-Z]", rest) and not re.match(r"\s+(?:" + _MON_RE + r"|[MTWFS][a-z]+day)\b", rest) else word


def _en_abbr(m):
    word = _EN_ABBR[m.lastindex - 1][1]; src = m.group()
    if word is None:                                                        # OK
        w = "Okay" if src[0] == "O" and (not m.start() or m.string[:m.start()].rstrip()[-1:] in ".!?" + '"') else "okay"
        return _keep_stop(m, w)
    if src[0].isupper() and word[0].islower() and (not m.start() or m.string[m.start() - 2:m.start()] in (". ", "! ", "? ")): word = word[0].upper() + word[1:]
    if word in ("et cetera", "Junior", "Senior", "Avenue", "Road", "Boulevard", "Incorporated", "Limited", "Corporation", "department"): return _keep_stop(m, word)
    return word


def _en_street(m):
    """St. and Dr. mean two things each: St. Louis, Mill St.; Dr. Lin, Elm Dr."""
    before, kind = m.string[:m.start()], m.group(1); rest = m.string[m.end():]
    prev = re.search(r"([A-Za-z0-9']+) $", before); prev = prev.group(1) if prev else ""
    name_after = re.match(r" ?[A-Z]", rest)
    is_name = bool(prev) and (prev[0].isupper() or prev[0].isdigit()) and prev not in _NOT_NAME
    numbered = is_name and re.search(r"[0-9]\w* (?:[A-Z][\w']* )*$", before)
    if name_after and not numbered: return "Saint" if kind == "St" else "Doctor"
    if not is_name: return "Street" if kind == "St" else "doctor"
    return _keep_stop(m, "Street" if kind == "St" else "Drive")


def _en_ampm(m):
    word = " " + m.group(1).upper() + " M"
    return _keep_stop(m, word) if "." in m.group() else word


def _en_money(m):
    sign, a, b, scale = m.group(1), m.group(2), m.group(3), m.group(4)
    one, many, cent, cents = _CUR[sign[-1]]
    rest = m.string[m.end():]
    if scale: return (_en_num(a) + (" to " + _en_num(b) if b else "")) + " " + _SCALE[scale.lower()] + " " + many
    if b: return _en_cash(a, "", "", cent, cents) + " to " + _en_cash(b, one, many, cent, cents)
    if re.match(r"[ -](?:bill|note|coin)\b", rest) or "." not in a and _en_adj(m): many = one
    return _en_cash(a, one, many, cent, cents)


def _en_adj(m):
    """a 16 GB stick, my $20 ticket: the unit stays singular in front of a noun"""
    return bool(re.search(r"\b(?:an?|the|this|that|my|your|our|his|her|their) \Z", m.string[:m.start()], re.I)) and bool(re.match(
        r" (?!(?:of|per|an?|and|or|to|in|at|on|for|from|by|with|is|was|are|were|i|you|we|they|he|she|it|more|less|off|away|ago|long|tall|wide|deep|high|later|before|after|into|over|left|extra|that|each)\b)[a-z]", m.string[m.end():]))


def _en_cash(a, one, many, cent, cents):
    whole, _, part = a.replace(",", "").partition("."); n = int(whole)
    if len(part) != 2 or not cent: return (_en_num(a) + " " + (one if n == 1 and not part else many)).strip()
    c = int(part); small = _en_int(c) + " " + (cent if c == 1 else cents)
    if not n and c: return small
    return (_en_int(n) + " " + (one if n == 1 else many)).strip() + (" and " + small if c else "")


def _en_qty(a, b): return _en_num(a) + (" to " + _en_num(b) if b else "")


def _en_unit(m):
    a, b, u = m.group(1), m.group(2), m.group(3); w = _EN_UNIT[re.sub(r"\s+", " ", u)]
    if not b and a.replace(",", "") == "1" or _en_adj(m):
        w = _ONE_UNIT.get(w) or re.sub(r"s( per |$)", r"\1", w, count=1)
    stop = m.group(4) or ""
    if stop and re.match(r"\s*[a-z0-9]", m.string[m.end():]): stop = ""
    return _en_qty(a, b) + " " + w + stop


def _en_time(m):
    h, mi, s = int(m.group(1)), int(m.group(2)), m.group(3)
    if re.search(r"\b(?:won|lost|lose|beat|score[ds]?|win|lead|leading|led|tied|ratio|odds)\b[^.!?]{0,25}$", m.string[:m.start()]) and not re.match(r" [AP] M", m.string[m.end():]): return _en_int(h) + " to " + _en_num(m.group(2))
    rest = m.string[m.end():]
    if mi: w = _en_int(h) + " " + _en_pair(mi)
    elif re.match(r" [AP] M|\s*o'clock", rest) and h: w = _en_int(h)
    elif h == 0 or h > 12: w = _en_int(h) + " hundred"
    else: w = _en_int(h) + " o'clock"
    return w + (" and " + _en_int(int(s)) + " second" + ("s" if int(s) != 1 else "") if s else "")


def _en_md(m):
    """March 14(th)(-16)(, 2026)"""
    mon = _MON[m.group(1)[:3].lower()]; d, e, y = m.group(2), m.group(3), m.group(4)
    if not 1 <= int(d) <= 31: return m.group()
    return mon + " " + _en_ord(int(d)) + (" to " + _en_ord(int(e)) if e else "") + (", " + _en_year(int(y)) if y else "")


def _en_dm(m):
    if not 1 <= int(m.group(2)) <= 31: return m.group()
    y = m.group(4)
    return (m.group(1) or "the ") + _en_ord(int(m.group(2))) + " of " + _MON[m.group(3)[:3].lower()] + (" " + _en_year(int(y)) if y else "")


def _en_frac(a, b, mixed=False):
    if b == 1: return _en_int(a)
    den = {2: "half", 4: "quarter"}.get(b) or _en_ord(b)
    if a == 1: return ("a " if mixed and b != 8 else "an " if mixed else "one ") + den
    return _en_int(a) + " " + ("halves" if b == 2 else den + "s")


_DATE_BEFORE = re.compile(r"\b(?:on|by|until|till|since|before|after|from|date|dated|due|day|[A-Z][a-z]+day,?|through|to)\s*:?\s*$")


def _en_slash(m):
    a, b, c = m.group(1), m.group(2), m.group(3); x, y = int(a), int(b); before = m.string[:m.start()]
    if c:
        year = int(_full_year(c))
        if _date_ok(x, y): return f"{_MONTHS[x - 1]} {_en_ord(y)}, {_en_year(year)}"
        if _date_ok(y, x): return f"{_MONTHS[y - 1]} {_en_ord(x)}, {_en_year(year)}"
        return " ".join(_en_num(v) for v in (a, b, c))
    if (x, y) == (24, 7): return "twenty-four seven"
    if (x, y) == (9, 11): return "nine eleven"
    if x == y and y >= 50: return _en_int(x) + " " + _en_int(y)
    if re.match(r"\s*(?:stars?|points?)\b", m.string[m.end():]) or x == y or y in (100, 1000): return _en_int(x) + " out of " + _en_int(y)
    if _date_ok(x, y) and (_DATE_BEFORE.search(before) or not (x < y and y in _COMMON_DEN)): return f"{_MONTHS[x - 1]} {_en_ord(y)}"
    return _en_frac(x, y) if x < y and y > 1 else _en_int(x) + " over " + _en_int(y)


def _en_iso(m):
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return f"{_MONTHS[mo - 1]} {_en_ord(d)}, {_en_year(y)}" if _date_ok(mo, d) else m.group()


def _en_phone(m):
    s = m.group(); plus = "plus " if s[0] == "+" else ""
    return plus + ", ".join(_en_digits(g) for g in re.findall(r"[0-9]+", s))


def _en_decade(m):
    n = int(m.group(1)); w = _en_year(n) if n >= 100 else _en_int(n)
    return re.sub(r"y$", "ies", w) if w.endswith("y") else w + "s"


_WHOLE_CODES = {"B12", "B6", "G20", "U20", "U21", "U18", "F16", "F150", "K12", "WD40", "AK47", "COVID19", "K9", "R2"}


def _en_letters(s): return " ".join(s.upper())


def _en_code(m):
    a, d, z = m.group(1), m.group(2), m.group(3)
    head = ("Covid" if a == "COVID" else _en_letters(a)) if a.isupper() else a
    body = _en_num(d) if a + d in _WHOLE_CODES or len(d.replace(",", "").partition(".")[0]) < 2 else _en_digits(d) if "." not in d else _en_num(d)
    return head + " " + body + (" " + _en_letters(z) if z else "")


def _en_numlet(m):
    d, z = m.group(1), m.group(2)
    return (_en_room(d) if len(d) == 3 else _en_num(d)) + " " + _en_letters(z)


_DIGIT_WORDS = re.compile(r"\b(?:codes?|pin|password|passcode|passwords|ext|extension|id|zip|serial|confirmation|tracking|reference|combination|ending in|digits?(?: are| is)?|number)\b(?:[^0-9.!?]{0,22})\Z", re.I)
_ROOM_WORDS = re.compile(r"\b(?:room|flight|bus|route|highway|interstate|suite|apartment|apt|unit|locker|boeing|line|channel|studio|tram|train)(?: number)? \Z", re.I)
_YEAR_NOT = re.compile(r"(?:[ -](?:people|men|women|children|more|or so|times?|other)\b| (?!was\b|is\b|has\b|as\b|this\b|his\b|its\b|us\b|does\b|always\b|sometimes\b|perhaps\b|across\b|unless\b|versus\b|plus\b)[a-z]+[^s\W]s\b)")


def _en_plain(m):
    s = m.group(); before, rest = m.string[max(0, m.start() - 44):m.start()], m.string[m.end():]
    if "," in s or "." in s: return _en_num(s)
    n = len(s)
    if n >= 3 and _DIGIT_WORDS.search(before) and not (n == 3 and re.search(r"number\b[^0-9]*\Z", before, re.I)): return _en_digits(s)
    if n in (3, 4) and _ROOM_WORDS.search(before): return _en_room(s)
    if n == 4 and 1100 <= int(s) <= 2099 and not _YEAR_NOT.match(rest): return _en_year(int(s))
    if n == 4 and int(s) % 100 == 0 and int(s) % 1000 and int(s) < 2000: return _en_int(int(s) // 100) + " hundred"
    if n >= 6 and not s.endswith("000"): return _en_digits(s)
    return _en_num(s)


def _en_range(m):
    a, b = m.group(1), m.group(2)
    if len(a) == 4 and a.isdigit() and 1100 <= int(a) <= 2099 and b.isdigit() and len(b) in (2, 4) and (len(b) == 2 or 1100 <= int(b) <= 2099): return _en_year(int(a)) + " to " + (_en_year(int(b)) if len(b) == 4 else _en_pair(int(b)))
    return _en_num(a) + " to " + _en_num(b)


def _en_version(m): return ("version " if m.group(1) else "") + " point ".join(_en_num(p) for p in m.group(2).split("."))


_B = r"(?<![A-Za-z0-9])(?<![0-9][.,])"                                                  # a number starts here
_NEG = r"(?:(?<![A-Za-z0-9.)])(?<![0-9)] )-(?=[0-9]))?"
_QTY = _B + "(" + _NEG + _N + r")(?:\s?[-~–]\s?(" + _N + r"))?"
_EN_RULES = [(re.compile(p), f) for p, f in [
    (r"(?<=[0-9])\s?([AaPp])(?:\.\s?[Mm]\.?|[Mm]\b)", _en_ampm),
    (r"'?\b([0-9]{2,3}0|[2-9]0)'?s\b", _en_decade),
    (r"(?<=[0-9])x(?=[0-9])|(?<=[0-9])\s?[x×]\s?(?=" + _N + r"\s?(?:cm|mm|km|m|ft|in|inch|inches|feet|meters|pixels|px)\b)", " by "),
    (r"\b([0-9]+(?:\.[0-9]+)?)x\b", lambda m: _en_num(m.group(1)) + " times"),
    (r"\b([0-9]{1,2}) ?h ?([0-9]{1,2}) ?m(?:in)?\b", lambda m: _en_int(int(m.group(1))) + (" hour " if m.group(1) == "1" else " hours ") + _en_int(int(m.group(2))) + (" minute" if m.group(2) == "1" else " minutes")),
    (r"(?<=[Cc]all )(?:911|999|112|988|311|411)\b|(?<=[Dd]ial )[0-9]{3,}\b", lambda m: _en_digits(m.group())),
    (r"\b([0-9]{4})[-/.]([0-9]{1,2})[-/.]([0-9]{1,2})\b(?![-/.][0-9])", _en_iso),
    (r"\b" + _MON_RE + r"\b\.? ([0-9]{1,2})(?:st|nd|rd|th)?\b(?:\s?[-–]\s?([0-9]{1,2})(?:st|nd|rd|th)?\b)?(?![:%]|[.,][0-9]| (?:people|percent)\b)(?:,? ([12][0-9]{3})\b(?!,[0-9]))?", _en_md),
    (r"\b([Tt]he )?([0-9]{1,2})(?:st|nd|rd|th)? (?:of )?" + _MON_RE + r"\b(?:,? ([12][0-9]{3})\b(?!,[0-9]))?", _en_dm),
    (r"((?:US|CA|AU|NZ|HK|A|C)?[$€£¥₩₹]) ?(" + _N + r")(?:\s?[-~–]\s?[$€£¥₩₹]?(" + _N + r"))?(?:\s?(thousand|million|billion|trillion|bn|[kKmMbB])\b)?", _en_money),
    (_QTY + r"\s?([€£円元¢])", lambda m: _en_qty(m.group(1), m.group(2)) + " cents" if m.group(3) == "¢" else _en_cash(m.group(1), *_CUR[m.group(3)]) if not m.group(2) else _en_qty(m.group(1), m.group(2)) + " " + _CUR[m.group(3)][1]),
    (r"\b([0-9]+\.[0-9]{2}) (dollars|euros|pounds)\b", lambda m: _en_cash(m.group(1), *_CUR[{"d": "$", "e": "€", "p": "£"}[m.group(2)[0]]])),
    (r"(?<![\w.,-])(?:\+[0-9]{1,3}[ -]?|1[ -])?(?:\([0-9]{2,4}\) ?|[0-9]{2,4}[ -])[0-9]{3,4}[ -][0-9]{4}(?![\w-])", _en_phone),
    (r"(?<![\w.,-])\+[0-9]{1,3}(?:[ -]?[0-9]{2,4}){2,4}(?![\w-])|(?<![\w.,-])[0-9]{3}-[0-9]{4}(?![\w-])|(?<![\w.,-])[0-9]+(?:-[0-9]+){3,}(?![\w-])", _en_phone),
    (r"(?:(?<=:[0-5][0-9])|(?<=[AP] M))\s?[-~–]\s?(?=[0-9])", " to "),
    (_B + r"([01]?[0-9]|2[0-4]):([0-5][0-9])(?::([0-5][0-9]))?(?![0-9:])", _en_time),
    (r"\b([0-9]+):([0-9]+)\b", lambda m: _en_num(m.group(1)) + " to " + _en_num(m.group(2))),
    (_QTY + r"\s?°\s?([CF]\b)?", lambda m: _en_qty(m.group(1), m.group(2)) + (" degree" if m.group(1) in ("1", "-1") and not m.group(2) else " degrees") + {"C": " Celsius", "F": " Fahrenheit"}.get(m.group(3), "")),
    (_QTY + r"\s?%", lambda m: _en_qty(m.group(1), m.group(2)) + " percent"),
    (r"(?<![\w.'])([0-9])'([0-9]{1,2})\b[\"']*", lambda m: _en_int(int(m.group(1))) + " foot " + _en_int(int(m.group(2)))),
    (r"(?<![\w.'\"])([0-9]+(?:\.[0-9]+)?)\"(?=[ ,.!?]|$)", lambda m: _en_num(m.group(1)) + (" inch" if m.group(1) == "1" else " inches")),
    (_QTY + r"(?:\s?(" + "|".join(re.escape(u) for u in sorted((u for u in _EN_UNIT if u not in ("s", "h", "m", "g", "V", "W", "l", "L")), key=len, reverse=True)) + r"|(?<=[0-9])[sh]|[mgVWlL]))(?![\w^/+]|'[a-z])(\.)?", _en_unit),
    (r"\b(v|v\.|V)([0-9]+(?:\.[0-9]+)*)\b", _en_version),
    (r"(?<=[A-Z]) (\b)([0-9]+(?:\.[0-9]+){2,})\b", lambda m: " " + _en_version(m)),
    (r"()\b([0-9]+(?:\.[0-9]+){2,})\b", _en_version),
    (r"(?<=ersion )()([0-9]+\.[0-9]+)\b", _en_version),
    (r"(?<![\d/.,])([0-9]+)[ -]([0-9]{1,2})/([0-9]{1,2})(?![\d/])", lambda m: _en_num(m.group(1)) + " and " + _en_frac(int(m.group(2)), int(m.group(3)), True) if int(m.group(2)) < int(m.group(3)) else m.group()),
    (r"(?<![\w/.])([0-9]{1,4})/([0-9]{1,4})(?:/([0-9]{4}|[0-9]{2}))?(?![\w/])", _en_slash),
    (r"\b([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:st|nd|rd|th)\b", lambda m: _en_ord(int(m.group(1).replace(",", "")))),
    (r"\b([A-Z]{1,5}|[Cc]ovid)-?([0-9]+(?:\.[0-9]+)?)([A-Z]{0,3})\b", _en_code),
    (r"\b([0-9]{1,4})([A-Z]{1,4})\b(?!')", _en_numlet),
    (r"\b(mp)([0-9])()\b", lambda m: "M P " + _en_num(m.group(2))),
    (r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", " "),
    (r"(?<=[0-9]) x (?=[0-9])|(?<=[0-9]) ?× ?(?=[0-9])", " times "),
    (r"(?<=[0-9]) ?\* ?(?=[0-9])", " times "), (r"(?<=[0-9]) ?÷ ?(?=[0-9])", " divided by "),
    (r"\^2(?![0-9])", " squared"), (r"\^3(?![0-9])", " cubed"), (r"\^(?=[0-9])", " to the power of "),
    (r"(?<![0-9-])(" + _N + r")\s?[-~–]\s?(" + _N + r")(?!-?[0-9]|\s?=)", _en_range),
    (r"(?<=[0-9]) ?- ?(?=" + _N + r" ?=)", " minus "),
    (_B + "~ ?(?=[0-9])", "about "), (r"# ?(?=[0-9])", "number "),
    (_NEG.rstrip("?") + "", "minus "), (r"(?<![0-9])\.(?=[0-9])", " point "),
    (_N, _en_plain)]]
_EN_SYMBOLS = [(re.compile(p), r) for p, r in [
    (r"\bC\+\+", "C plus plus"), (r"\b([CF])#", r"\1 sharp"), (r"\band ?/ ?or\b", "and or"), (r"#(?=[A-Za-z])", " hashtag "), (r"\s*&\s*", " and "), (r"\s*@\s*", " at "),
    (r"\s*\+\s*(?=\w)", " plus "), (r"(?<=\w)\+", " plus"), (r"\s*=+\s*", " equals "), (r"±\s*", " plus or minus "), (r"\s*≈\s*", " is about "), (r"√\s*", " the square root of "),
    (r"\s*≤\s*", " is at most "), (r"\s*≥\s*", " is at least "), (r"(?<=\w) ?< ?(?=\w)", " is less than "), (r"(?<=\w) ?> ?(?=\w)", " is more than "),
    (r"\s*(?:->|=>|→|⇒|➡)\s*", " to "), (r"°\s?C\b", " degrees Celsius"), (r"°\s?F\b", " degrees Fahrenheit"), (r"°", " degrees"), (r"%", " percent"), (r"\$", " dollars "), (r"€", " euros "), (r"£", " pounds "), (r"¥", " yen "),
    (r"(?<=[a-z])\s?/\s?(?=(?:hour|hr|day|week|month|year|night|person|minute|second|kilogram|pound|liter|piece|page)\b)", " per "), (r"(?<=[A-Za-z])/(?=[A-Za-z])", " or ")]]
_EN_SYM_HINT = re.compile(r"[&@+=±≈√≤≥<>→⇒➡°%$€£¥/#]")
_EN_DOTTED = re.compile(r"\b(?:[A-Z]\.){2,}(?:[A-Z]\b)?")
_EN_CAPS = re.compile(r"\b[A-Z]{2,6}(?:s\b|\b)")
_EN_SPAN = re.compile(r"\b((?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day|January|February|March|April|May|June|July|August|September|October|November|December)\s?[-–]\s?(?=[A-Z])")
_EN_DAYS = re.compile(r"\b(Mon|Tues?|Wed|Thu|Thurs?|Fri|Sat|Sun)\.?\s?[-–]\s?(Mon|Tues?|Wed|Thu|Thurs?|Fri|Sat|Sun)\b")
_EN_NUMSTART = re.compile(r"(^|(?<![.])[.!?][\"']? +)(?=[\"'(]*[$€£¥#+~-]?\.?[0-9])")
_EN_ROMAN = re.compile(r"\b(World War|Part|Chapter|Episode|Act|Volume|Phase|Type|Level|Season|Book|Stage|Grade) (I{1,3}|IV|VI{0,3}|IX|X)\b(?!')")
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}


def _en_caps(m):
    w = m.group(); s = w[-1] == "s"; core = w[:-1] if s else w; text = m.string
    if core == "PHD": return "P H D" + ("'s" if s else "")
    spell = core in _EN_LETTERS or not re.search(r"[AEIOUY]", core) and core not in _EN_SHOUT and not re.fullmatch(r"(.)\1*", core)
    if spell and core in _EN_AMBIGUOUS:
        if core == "IT": spell = bool(re.match(r" (?:department|team|guy|support|person|help|desk|job|staff|manager|people|specialist|company)\b", text[m.end():])) or bool(re.search(r"\b(?:in|the|our|from|call|ask|to|with) $", text[:m.start()])) and not re.search(r"[A-Z]{2,} $", text[:m.start()])
        elif not re.search(r"[a-z]{2,}", text): spell = False
        elif core == "US": spell = bool(re.search(r"\b[Tt]he $", text[:m.start()])) or bool(re.match(r" [a-z]", text[m.end():])) and not re.search(r"[A-Z]{2,} $|\b(?:of|for|with|and|to) $", text[:m.start()])
        elif core in ("AM", "ER", "MC", "AR", "PE", "BA"): spell = not re.search(r"[A-Z]{2,} $|\bI $", text[:m.start()])
    return _en_letters(core) + ("'s" if s else "") if spell else w


def _en(t):
    if _EN_ABBR_HINT.search(t):
        t = _EN_DOTTED.sub(lambda m: _en_letters(m.group().replace(".", "")) + ("." if m.group()[-1] == "." and not t[m.end():].strip() else ""), t)
        t = _EN_ABBR_RE.sub(_en_abbr, t)
        t = re.sub(r"\b(St|Dr)\.", _en_street, t)
        t = re.sub(r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)(?:s|rs?|nes)?\.(?=,? (?:[0-9]|at\b|[A-Z][a-z]+\.? [0-9])|\s?[-–])", lambda m: _DAY[m.group(1).lower()], t)
        t = re.sub(r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.(?= [a-z0-9])", lambda m: _MON[m.group(1)[:3].lower()], t)
    if "-" in t or "–" in t:
        t = _EN_SPAN.sub(r"\1 to ", t)
        t = _EN_DAYS.sub(lambda m: _DAY[m.group(1)[:3].lower()] + " to " + _DAY[m.group(2)[:3].lower()], t)
    t = _EN_ROMAN.sub(lambda m: m.group(1) + " " + (_en_int(_ROMAN[m.group(2)]).capitalize() if m.group(1) == "World War" else _en_int(_ROMAN[m.group(2)])) if len(m.group(2)) > 1 or m.group(1) != "Act" else m.group(), t)
    if _ANY_DIGIT.search(t):
        t = _EN_NUMSTART.sub(lambda m: m.group(1) + _SENT, t)
        t = _SPACED_DIGITS.sub(lambda m: _en_digits(m.group()), t)
        for p, f in _EN_RULES: t = p.sub(f, t)
    if _EN_SYM_HINT.search(t):
        for p, r in _EN_SYMBOLS: t = p.sub(r, t)
    t = _EN_CAPS.sub(_en_caps, t)
    if _SENT in t: t = re.sub(_SENT + r"([\s\"'(]*)([a-z]?)", lambda m: m.group(1) + m.group(2).upper(), t)
    return _en_last(t)


_EN_LAST = [(re.compile(p), r) for p, r in [
    (_ELLIPSIS + "+", "..."), (r"[\"“”*_^]+", ""), (r"\s+[-–—]+\s+|\s*—+\s*|\s*--+\s*|\s*–\s*", ", "), (r"\s*[;:|、,(\[{]+\s*", ", "), (r"\s*[)\]}]+", ","), (r"。", ". "),
    (r"[^\w\s,.!?'-]", " "), (r"_", " "),
    (r"(?<![A-Za-z0-9])'(?!(?:em|cause|til|bout|twas|tis|round|n|kay|scuse|fraid|specially|nother|cuz|tude|neath|gainst|ere|sup)\b)(?=[A-Za-z])", ""), (r"(?<![A-Za-z])'(?![A-Za-z])|(?<=[,.!?])'", ""),
    (r"\s+", " "), (r" (?=[,.!?])", "")]]
_EN_FIX = re.compile(r"[,.!?][ ,.!?]*[,.!?]|(?<=[A-Za-z']),(?=[^\s])|(?<=[A-Za-z'])[!?](?=[A-Za-z])|(?<=[a-z']{2})\.(?=[A-Z][a-z])")
_EN_PLAIN = re.compile(r"[A-Za-z']+(?:[,.!?]? [A-Za-z']+)*[.!?]?\Z")


def _marks(run, dots, comma, stop):
    """One mark out of a run of marks: the strongest wins, an ellipsis before ! or ? stays."""
    q, e = "?" in run, "!" in run; end = "?!" if q and e else "?" if q else "!" if e else ""
    if dots in run: return dots + end
    return end or (stop if stop in run else comma)


def _en_run(m):
    s = m.group(); rest = m.string[m.end():]; tight = bool(re.match(r"[A-Za-z0-9']", rest))
    if len(s) == 1: return s + " "
    if re.fullmatch(r"\.{2,}", s): return "..." + (" " if tight and m.start() else "")
    parts = re.split(r"(?<=[.!?]) (?=\.\.\.)", s)                           # "No. ...well" is two things, not one run
    if len(parts) == 2 and not parts[0].endswith("..") and re.fullmatch(r"\.{3,}", parts[1]) and tight: return _marks(parts[0], "...", ",", ".") + " ..."
    s = s.replace(" ", "") if "..." not in s.replace(" ", "") or ".." in s else re.sub(r"\.( \.)+", ".", s).replace(" ", "")
    return _marks(re.sub(r"\.{2,}", "...", s), "...", ",", ".") + (" " if tight else "")


def _en_last(t):
    t = t.strip()
    if not _EN_PLAIN.match(t):
        for p, r in _EN_LAST: t = p.sub(r, t)
        t = _EN_FIX.sub(_en_run, t)
        t = re.sub(r"^[ ,!?]+(?=.)|^\.(?!\.\.)[ ,.]*|(?<=[^,]),$|\s+-$", "", re.sub(r"\s+", " ", t.strip()))
    return t.strip()


# ====================================================================================================================
# Chinese
# ====================================================================================================================
_ZD = "零一二三四五六七八九"
# 2 is 两 in front of these (longest first); everything in _ZH_ER keeps 二 even though it starts like one of them
_ZH_LIANG = re.compile(r"\s?(?:个|位|名|张|本|只|条|件|杯|瓶|盒|袋|包|台|辆|家|间|座|层|次|遍|回|趟|天|年|周|星期|小时|分钟|秒|点|块|元|美元|欧元|英镑|日元|毛|角|分|米|厘米|毫米|公里|千米|公斤|千克|克|寸|尺|斤|吨|升|毫升|度|倍|种|"
                       r"份|场|首|双|对|套|颗|粒|片|根|支|枝|把|头|匹|棵|朵|束|门|节|课|篇|句|段|页|站|步|圈|岁|口|人|顿|碗|盘|勺|滴|项|批|组|排|行|列|集|季|期|版|轮|届|代|户|大|小|封|幅|栋|架|艘|部|则|道|盏|扇|面|则|多|兆|G\b|T\b|K\b|半|成|集|罐|桶|箱|篮|串|"
                       r"平方|立方|海里|英里|英寸|英尺|磅|杆|针|声|眼|下|餐|晚|夜|刻|款|样|处|万|亿|千|百)")
_ZH_ER = re.compile(r"\s?(?:年级|年代|分之|次元|手|胎|维|进制|月|日|号|楼|路|班|级|等|线|环|两|十|百零)")
_ZH_HM = re.compile(r"(?<![0-9])([0-9]{1,2}) ?h ?([0-9]{1,2}) ?m(?:in)?(?![A-Za-z])")
_ZH_UNIT = {"km/h": "公里", "km^2": "平方公里", "m^2": "平方米", "cm^2": "平方厘米", "m^3": "立方米", "m/s": "米每秒", "km": "公里", "cm": "厘米", "mm": "毫米", "kg": "公斤", "mg": "毫克", "ml": "毫升", "mL": "毫升", "min": "分钟", "kcal": "千卡",
            "GB": "G", "MB": "兆", "TB": "T", "KB": "K", "kWh": "度电", "kW": "千瓦", "mAh": "毫安时", "GHz": "吉赫兹", "MHz": "兆赫兹", "kHz": "千赫兹", "Hz": "赫兹", "dB": "分贝", "Mbps": "兆每秒", "mph": "英里每小时", "lbs": "磅", "lb": "磅", "oz": "盎司", "ft": "英尺",
            "m": "米", "g": "克", "L": "升", "l": "升", "h": "小时", "s": "秒", "W": "瓦", "V": "伏"}
_ZH_CUR = {"$": "美元", "€": "欧元", "£": "英镑", "円": "日元", "₩": "韩元"}


def _zh_digits(s, code=False): return "".join((ZH_CODE_ONE if code and c == "1" else _ZD[int(c)]) for c in s if c.isdigit())


def _zh_sec(n, first):
    out = ""; gap = False
    for v, u in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d = n // v % 10
        if not d: gap = bool(out); continue
        if gap: out += "零"; gap = False
        if d == 2 and (v == 1000 or v == 100 and first and not out): out += "两" + u
        elif d == 1 and v == 10 and first and not out: out += "十"
        else: out += _ZD[d] + u
    return out


def _zh_int(n):
    if n == 0: return "零"
    if n >= 10 ** 16: return _zh_digits(str(n))
    if n >= 10 ** 8: head, low, unit = _zh_int(n // 10 ** 8), n % 10 ** 8, "亿"
    elif n >= 10 ** 4: head, low, unit = _zh_int(n // 10 ** 4), n % 10 ** 4, "万"
    else: return _zh_sec(n, True)
    if head == "二": head = "两"
    if not low: return head + unit
    tail = _zh_int(low) if low >= 10 ** 4 else _zh_sec(low, False)
    if low >= 10 ** 4: return head + unit + ("零" if low < 10 ** 7 else "") + tail
    return head + unit + ("零" if low < 1000 else "") + tail


def _zh_num(s, two=False):
    """two=True: a measure word follows, so a lone 2 is 两."""
    s = s.replace(",", "")
    if s.startswith("-"): return "负" + _zh_num(s[1:], two)
    a, _, b = s.partition(".")
    w = _zh_digits(a) if len(a) > 1 and a[0] == "0" else _zh_int(int(a or 0))
    if b: return w + "点" + _zh_digits(b)
    return "两" if two and w == "二" else w


def _zh_minutes(h, mi, sec=None):
    w = _zh_num(str(h), True) + "点"
    if sec: return w + ("零" if 0 < mi < 10 else "") + _zh_int(mi) + "分" + _zh_int(int(sec)) + "秒"
    if mi == 30: return w + "半"
    return w + (("零" if mi < 10 else "") + _zh_int(mi) + "分" if mi else "")


_ZH_SCORE = re.compile(r"(?:比分|赢|输|战胜|击败|打成|领先|落后|战平|踢成|打了|比例|最终|胜|负|平)[^。!?]{0,8}\Z")


def _zh_time(m):
    h, mi = int(m.group(1)), int(m.group(2)); ap = m.group(4)
    if _ZH_SCORE.search(m.string[:m.start()]): return _zh_int(h) + "比" + _zh_int(mi)
    return (_zh_part(ap, h) if ap else "") + _zh_minutes(h, mi, m.group(3))


def _zh_part(ap, h):
    if ap[0] in "aA": return "凌晨" if h < 6 or h == 12 else "上午"
    return "晚上" if 6 <= h < 12 else "中午" if h == 12 else "下午"


def _zh_date(y, mo, d): return ((_zh_digits(y) + "年") if y else "") + _zh_int(int(mo)) + "月" + _zh_int(int(d)) + "日"


def _zh_slash(m):
    a, b, c = m.group(1), m.group(2), m.group(3); x, y = int(a), int(b)
    if c: return _zh_date(_full_year(c), a, b) if _date_ok(x, y) else _zh_date(_full_year(c), b, a) if _date_ok(y, x) else m.group().replace("/", " ")
    dated = re.search(r"(?:在|到|于|从|截止|日期|生日|周.|星期.|明天|今天|昨天|后天)\s*\(?\Z", m.string[:m.start()]) or re.match(r"\s*(?:号|日|之前|以前|开始|截止|\(?周|\(?星期)", m.string[m.end():])
    if _date_ok(x, y) and (dated or not (x < y and y in _COMMON_DEN)): return _zh_date("", a, b)
    if x == y or x > y: return _zh_int(x) + "比" + _zh_int(y)
    return _zh_int(y) + "分之" + _zh_int(x)


def _zh_yuan(m):
    """¥12.50 -> 十二块五, ¥3.25 -> 三块两毛五"""
    a, b, scale = m.group(1).replace(",", ""), m.group(2), m.group(3) or ""
    if scale or b or not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,2})?", a): return _zh_num(a, bool(b) or bool(scale)) + ("到" + _zh_num(b, True) if b else "") + scale + "块"
    whole, _, part = a.partition("."); j, f = int((part + "00")[0]), int((part + "00")[1]); n = int(whole)
    if not j and not f: return _zh_num(whole, True) + "块"
    jiao = ("两" if j == 2 and (f or not n) else _ZD[j]) + ("毛" if f or not n else "") if j else "零" if n else ""
    return (_zh_num(whole, True) + "块" if n else "") + jiao + (_ZD[f] + ("" if j else "分") if f else "")


def _zh_qty(m):
    a, b, u = m.group(1), m.group(2), _ZH_UNIT[m.group(3)]
    w = _zh_num(a, True) + ("到" + _zh_num(b, True) if b else "") + u
    if m.group(3) == "km/h": return w if re.search(r"(?:时速|每小时)[^0-9]{0,4}\Z", m.string[:m.start()]) else "每小时" + w
    return w


def _zh_temp(m):
    a, b, u = m.group(1), m.group(2), m.group(3); f = "华氏" if u == "F" else ""
    if a.startswith("-"): return "零下" + f + _zh_num(a[1:], True) + ("到" + _zh_num(b, True) if b else "") + "度"
    return f + _zh_num(a, bool(b)) + ("到" + _zh_num(b) if b else "") + "度" if not (a == "2" and not b) else f + "两度"


_ZH_CODE_BEFORE = re.compile(r"(?:码|号码|编号|尾号|订单号|单号|卡号|分机号?|后[四六八]位|密码|工号|学号|车牌号?|车牌尾号|序列号|门牌号?|航班号?|拨打?|打|致电|热线|电话|账号|代码|PIN|ID|房间|号)(?:[是为叫::,\s]|就是|分别是|前面的)*\Z")
_ZH_ROOM_AFTER = re.compile(r"\s?(?:路(?!程|人)|室|号房|房间|房(?!子|价|租)|次列车|次航班|航班|号线公交|号公交)")
_ZH_AGO = re.compile(r"年(?:前(?!后)|来|间|之?后的今天|(?:的|悠久)?历史|左右|的时间|的老|之久|内|没|不|才)")
_ZH_SPAN_BEFORE = re.compile(r"(?:近|约|大约|大概|差不多|有|了|过|超过|整整|将近|足足|长达|每|才|只要|需要|用|花)\s*\Z")


def _zh_year(m):
    s, after = m.group(1), m.string[m.end() - 1:]; n = int(s); before = m.string[max(0, m.start() - 6):m.start()]
    if len(s) == 4: whole = n % 100 == 0 and (_ZH_AGO.match(after) or _ZH_SPAN_BEFORE.search(before)) or not 1000 <= n <= 2999
    elif len(s) == 3: whole = not re.search(r"公元前?\Z", before)
    elif len(s) == 2: whole = s[0] != "0" and (n < 50 or n % 10 == 0 or bool(_ZH_AGO.match(after)) or bool(_ZH_SPAN_BEFORE.search(before)))
    else: whole = True
    if after[1:2] == "级" and len(s) < 4: return _zh_int(n) + "年"
    return (_zh_num(s, True) if whole else _zh_digits(s)) + "年"


def _zh_plain(m):
    s = m.group(1); scale = m.group(2) or ""; before, after = m.string[max(0, m.start() - 12):m.start()], m.string[m.end():]; prev = before[-1:]
    if scale:
        return _zh_num(s, scale != "十") + scale
    if "," in s or "." in s: return _zh_num(s)
    n = len(s)
    if n >= 2 and s[0] == "0": return _zh_digits(s, n > 2)
    if n == 3 and _ZH_ROOM_AFTER.match(after): return _zh_digits(s)
    if n == 4 and re.match(r"\s?(?:室|号房|房间|次列车|次航班|航班|次(?=[,。]|$))", after): return _zh_digits(s)
    if n >= 3 and _ZH_CODE_BEFORE.search(before) and not _ZH_LIANG.match(after) and not after.startswith("号"): return _zh_digits(s, True)
    if n >= 6 and not s.endswith("00") and not _ZH_LIANG.match(after) or n == 5 and not s.endswith("00") and not _ZH_LIANG.match(after): return _zh_digits(s, True)
    if prev in "米块" and prev and n <= 2 and not _ZH_LIANG.match(after) and re.search(r"[0-9零一二两三四五六七八九十百千万]\s?[米块]\Z", before): return _zh_digits(s)
    if prev and prev in "万千" and n == 3 and int(s) >= 100 and prev == "万": return "零" + _zh_sec(int(s), False)
    if prev and prev in "万亿" and n == 4: return _zh_sec(int(s), False)
    if s == "2": return "两" if prev != "第" and not re.search(r"(?:地下|负|[A-Za-z点])\Z", before) and _ZH_LIANG.match(after) and not _ZH_ER.match(after) else "二"
    return _zh_num(s)


def _zh_range(m):
    a, b = m.group(1), m.group(2); after = m.string[m.end():]; before = m.string[:m.start()]
    if _ZH_SCORE.search(before): return _zh_num(a) + "比" + _zh_num(b)
    if re.match(r"\s?年(?!级|前)", after) and len(b) == 4: return _zh_digits(a) + "到" + _zh_digits(b)
    two = bool(_ZH_LIANG.match(after)) and not _ZH_ER.match(after) and not before.endswith("第")
    if not two and re.fullmatch("(?:19|20)[0-9]{2}", a) and re.fullmatch("(?:19|20)[0-9]{2}", b) and not re.match(r"\s?[级]", after): return _zh_digits(a) + "到" + _zh_digits(b)
    return _zh_num(a, two) + "到" + _zh_num(b, two)


_WORD_ACRONYMS = {"NASA", "NATO", "UNESCO", "UNICEF", "FIFA", "IKEA", "LEGO", "COVID", "OPEC", "JAXA", "LINE", "RAM", "SIM", "PIN", "GIF", "JPEG", "LASER", "WIFI", "ASEAN", "OK", "IELTS", "TOEFL", "TOEIC", "AIDS", "ZARA", "NIKE", "SONY"}


def _zh_caps(m):
    w = m.group()
    return {"WIFI": "WiFi"}.get(w, w) if w in _WORD_ACRONYMS else " ".join(w)


_ZN = "((?:(?<![A-Za-z0-9.)])-)?" + _N + ")"
_ZH_RULES = [(re.compile(p), f) for p, f in [
    (r"(?<![0-9])([0-9]{4})[-/.]([0-9]{1,2})[-/.]([0-9]{1,2})(?![0-9]|[-/.][0-9])", lambda m: _zh_date(m.group(1), m.group(2), m.group(3)) if _date_ok(int(m.group(2)), int(m.group(3))) else m.group().replace("-", " ").replace("/", " ")),
    (r"(?<![0-9])([0-9]{4})年?\s?[-~到至]\s?([0-9]{4})(?=年)", lambda m: _zh_digits(m.group(1)) + ("年" if "年" in m.group() else "") + "到" + _zh_digits(m.group(2))),
    (r"(?<![0-9])(?<![0-9][.,])1[3-9][0-9]-?[0-9]{4}-?[0-9]{4}(?![0-9])|(?<![0-9-])(?<![0-9][.,])0[0-9]{2,3}-[0-9]{7,8}(?![0-9])|(?<![0-9-])(?<![0-9][.,])(?:\+[0-9]{1,3}[ -]?)?[0-9]{3,4}(?:[- ][0-9]{3,4}){2}(?![0-9-])|(?<![0-9-])(?<![0-9][.,])[0-9]{3}-[0-9]{4}(?![0-9-])", lambda m: ",".join(_zh_digits(g, True) for g in re.findall(r"[0-9]+", m.group()))),
    (r"(?<=:[0-5][0-9])\s?[-~]\s?(?=[0-9])", "到"),
    (r"(?<![0-9:.])([01]?[0-9]|2[0-4]):([0-5][0-9])(?::([0-5][0-9]))?(?![0-9:])(?:\s?([AaPp])\.?\s?[Mm]\b\.?)?", _zh_time),
    (r"(?<![0-9:.])(1[0-2]|[1-9])\s?([AaPp])(?:\.\s?[Mm]\.?|[Mm]\b)", lambda m: _zh_part(m.group(2), int(m.group(1))) + _zh_num(m.group(1), True) + "点"),
    (r"([0-9]+)\s?:\s?([0-9]+)", lambda m: _zh_num(m.group(1)) + "比" + _zh_num(m.group(2))),
    (r"(?<![0-9.])([0-9]{1,2})点30分?(?![0-9钟])", lambda m: _zh_num(m.group(1), True) + "点半"),
    (r"(?<![0-9.])([0-9]{1,2})点0?([0-9])分", lambda m: _zh_num(m.group(1), True) + "点" + ("零" if m.group(2) != "0" else "") + _ZD[int(m.group(2))] + "分"),
    (r"¥ ?" + _ZN + r"(?:\s?[-~]\s?¥?(" + _N + r"))?\s?([万亿])?元?", _zh_yuan),
    (r"(?:US|HK|A)?([$€£₩]) ?" + _ZN + r"(?:\s?[-~]\s?[$€£₩]?(" + _N + r"))?\s?([万亿])?", lambda m: _zh_num(m.group(2), not m.group(4) or m.group(4) == "万") + ("到" + _zh_num(m.group(3), True) if m.group(3) else "") + (m.group(4) or "") + _ZH_CUR[m.group(1)]),
    (_ZN + r"\s?([€£円₩])", lambda m: _zh_num(m.group(1), True) + _ZH_CUR[m.group(2)]),
    (_ZN + r"%?\s?[-~到至]\s?(" + _N + r")\s?%", lambda m: "百分之" + _zh_num(m.group(1)) + "到" + _zh_num(m.group(2))),
    (r"(?<![0-9])(?<![0-9][.,])100\s?%", "百分之百"),
    (_ZN + r"\s?([%‰])", lambda m: ("负" if m.group(1)[0] == "-" else "") + ("百" if m.group(2) == "%" else "千") + "分之" + _zh_num(m.group(1).lstrip("-"))),
    (_ZN + r"(?:\s?[-~]\s?(" + _N + r"))?\s?°\s?([CF])?(?![A-Za-z])", _zh_temp),
    (r"(?<![A-Za-z0-9.)])()-(" + _N + r")(?=\s?(?:[到至~-]-?[0-9.]+\s?)?度)", lambda m: "零下" + _zh_num(m.group(2), True)),
    (_ZN + r"(?:\s?[-~]\s?(" + _N + r"))?\s?(" + "|".join(re.escape(u) for u in sorted(_ZH_UNIT, key=len, reverse=True)) + r")(?![A-Za-z0-9^/])", _zh_qty),
    (r"(?<![0-9/.])([0-9]+)又([0-9]+)/([0-9]+)|(?<![0-9/.])([0-9]+) ([0-9]{1,2})/([0-9]{1,2})(?![0-9/])", lambda m: _zh_int(int(m.group(1) or m.group(4))) + "又" + _zh_int(int(m.group(3) or m.group(6))) + "分之" + _zh_int(int(m.group(2) or m.group(5)))),
    (r"(?<![0-9/.])([0-9]{1,4})/([0-9]{1,4})(?:/([0-9]{4}|[0-9]{2}))?(?![0-9/])", _zh_slash),
    (r"\b[vV]([0-9]+(?:\.[0-9]+)*)", lambda m: "版本" + "点".join(_zh_num(p) for p in m.group(1).split("."))),
    (r"(?<![0-9.])[0-9]+(?:\.[0-9]+){2,}", lambda m: "点".join(_zh_num(p) for p in m.group().split("."))),
    (r"(?<![0-9])([0-9]+)(?:st|nd|rd|th)\b", lambda m: "第" + _zh_num(m.group(1))),
    (r"([A-Za-z]+)-?([0-9]+)(?:-([0-9]+))?(?![0-9]*\.[0-9])", lambda m: (m.group(1) if m.group(1).isupper() else m.group(1) + ("" if len(m.group(1)) == 1 else " ")) + (_zh_digits(m.group(2)) if len(m.group(2)) > 1 and m.group(1).isupper() else _zh_num(m.group(2))) + (_zh_digits(m.group(3)) if m.group(3) else "")),
    (r"(?<![0-9])(?<![0-9][.,])([0-9]{1,4})年", _zh_year),
    (r"(?<![0-9-])(?<![0-9][.,])(" + _N + r")\s?[-~]\s?(" + _N + r")(?![0-9-]|\s?=)", _zh_range),
    (r"(?<![0-9])(?<![0-9][.,])()2到(?=[0-9]+\s?(?:个|度|天|小时|分钟|公里|米|块|人|次|周|年(?!级)|岁|位|张|杯|层|斤|公斤|元|种|倍))", "两到"),
    (r"(?<=[0-9])\s?[x×*]\s?(?=[0-9])", "乘"), (r"(?<=[0-9])\s?÷\s?(?=[0-9])", "除以"), (r"(?<=[0-9])\s?-\s?(?=" + _N + r"\s?=)", "减"), (r"(?<=[0-9])\s?\+\s?(?=[0-9])", "加"),
    (r"\^2", "平方"), (r"\^3", "立方"), (r"\^(?=[0-9])", "的次方"), (r"(?<=[0-9])\+", "加"),
    (r"(?:#|[Nn][Oo]\.) ?([0-9]+)", lambda m: "第" + _zh_num(m.group(1)) if m.group(0)[0] in "Nn" else _zh_num(m.group(1)) + "号"),
    (r"~\s?(?=[0-9])", "大约"), (r"(?<![A-Za-z0-9])-(?=[0-9])", "负"), (r"(?<=[A-Za-z0-9])-(?=[0-9])", " "),
    (r"(" + _N + r")(?:\s?([百千万亿]))?", _zh_plain)]]
_ZH_SYMBOLS = [(re.compile(p), r) for p, r in [
    (r"#([^#\s]+)#", r"\1"), (r"#", ""), (r"\s*&\s*", "和"), (r"\s*[=]+\s*", "等于"), (r"\bC\+\+", "C加加"), (r"\s*\+\s*", "加"), (r"\s*@\s*", " at "), (r"\s*×\s*", "乘"), (r"\s*÷\s*", "除以"), (r"%", "百分号"), (r"±\s*", "正负"),
    (r"\s*≈\s*", "约等于"), (r"\s*(?:->|=>|→|⇒|➡)\s*", "到"), (r"\s*<\s*", "小于"), (r"\s*>\s*", "大于"), (r"\bvs\b\.?|\bVS\b\.?", "对"), (r"°C?", "度"), (r"\$", "美元"), (r"¥", "元"), (r"(?<=[\u4e00-\u9fff])/(?=[\u4e00-\u9fff])", "或")]]
_ZH_ABBR = [(re.compile(p), r) for p, r in [(r"\bDr\.?(?= ?[A-Z])", "Doctor"), (r"\bMr\.?(?= ?[A-Z])", "Mister"), (r"\bMrs\.?(?= ?[A-Z])", "Missus"), (r"\bMs\.?(?= ?[A-Z])", "Miz"), (r"\bSt\.(?= ?[A-Z])", "Saint"), (r"[,,]?\s*\betc\.?(?![a-z])", "等等"), (r"\be\.g\.,?\s*", "比如"), (r"\bi\.e\.,?\s*", "也就是")]]
_CJK = "\\u3005-\\u3007\\u3040-\\u30ff\\u3400-\\u9fff\\uf900-\\ufaff"
_CJK_PUNCT = ",.!?;:,。、…"


def _zh(t):
    if re.search(r"[A-Za-z]", t):
        if "." in t or "etc" in t or "Dr" in t or "Mr" in t:
            for p, r in _ZH_ABBR: t = p.sub(r, t)
            t = _EN_DOTTED.sub(lambda m: m.group().replace(".", ""), t)
    if "~" in t or "-" in t or "—" in t:
        t = re.sub(r"(?<=[点分日号月年半天时周])\s?[-~—]+\s?(?=[0-9上下早晚中凌周星明])|(?<=[周期][一二三四五六日天])\s?[-~—]+\s?(?=[周星])", "到", t)
    if any("0" <= c <= "9" for c in t):
        t = _SPACED_DIGITS.sub(lambda m: _zh_digits(m.group(), True), t)
        t = _ZH_HM.sub(r"\1小时\2分钟", t)
        for p, f in _ZH_RULES: t = p.sub(f, t)
    if re.search(r"[#&=+@×÷%±≈→⇒➡<>$¥°/]|\bvs\b|\bVS\b", t):
        for p, r in _ZH_SYMBOLS: t = p.sub(r, t)
    if re.search(r"[A-Z]{2}", t): t = re.sub(r"(?<![A-Za-z])[A-Z]{2,5}(?![A-Za-z])", _zh_caps, t)
    return _cj_last(t, ",", _ZH_LAST)


# ---------- last step for Chinese and Japanese ----------------------------------------------------------------------
def _cj_table(comma, keep, wave):
    return [(re.compile(p), r) for p, r in [
        (_ELLIPSIS + "+|\\.{2,}|。{2,}|・{3,}|…+", "…"), (r"(?<=[A-Za-z])\.(?=[A-Za-z])", " "), (r"\.", "。"),
        (r"~+", "~") if wave else (r"~+(?=\s*(?:[,。!?…、]|$))", ""), (r"~", "~" if wave else comma),
        (r"[\"“”‘’「」『』《》〈〉【】〔〕*_^`]+", ""), (r"\s*(?:[—–]+|--+)\s*", comma), (r"\s*[;:|(\[{,]+\s*", comma), (r"\s*[)\]}]+", comma),
        (r"(?<![A-Za-z])'|'(?![A-Za-z])|(?<![A-Za-z])-|-(?![A-Za-z])", " "), (r"[^\w\s" + re.escape(keep) + r"'-]", " "), (r"_", " "),
        (r"\s+", " "), (r"(?<![A-Za-z]) | (?![A-Za-z])", "")]]


_ZH_LAST = _cj_table(",", ",。!?、…", False)
_JA_LAST = _cj_table("、", "、。!?…~ー", True)
_CJ_RUN = re.compile(r"[,。!?、…]{2,}")


def _cj_last(t, comma, table):
    t = t.strip()
    for p, r in table: t = p.sub(r, t)
    t = _CJ_RUN.sub(lambda m: _marks(m.group().replace("、", comma) if comma == "," and "," in m.group() else m.group(), "…", comma, "。"), t)
    return re.sub(r"^[,。!?、]+(?=.)|(?<=.)[,、]$", "", t)


# ====================================================================================================================
# Japanese
# ====================================================================================================================
_JD = "ゼロ 一 二 三 四 五 六 七 八 九".split()
_JK = ["", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"]
_KV = {c: i for i, c in enumerate("〇一二三四五六七八九")}
_KU = {"十": 10, "百": 100, "千": 1000}
_KG = {"万": 10 ** 4, "億": 10 ** 8, "兆": 10 ** 12}
# Counters whose reading changes. kind: how the sound changes; kana: the counter's own reading.
#   b: 一本 いっぽん 三本 さんぼん    p: 一分 いっぷん 三分 さんぷん 四分 よんぷん    k: 一回 六回 十回 百回    g: like k, 三 is voiced
#   s: 一冊 八冊 十冊    z: like s, 三 is voiced (三足 さんぞく)    t: like s, for 点 頭 通    0: only 十 changes
_JC = {}
for _k, _w in {
    "b": "本 ほん 匹 ひき 杯 はい 票 ひょう", "p": "分 ふん 泊 はく 発 はつ 歩 ほ 敗 はい 品 ひん",
    "k": "回 かい 個 こ 箇 こ 件 けん 曲 きょく か月 かげつ カ月 かげつ か所 かしょ カ所 かしょ か国 かこく カ国 かこく か条 かじょう 級 きゅう 斤 きん 巻 かん 球 きゅう 缶 かん 区 く 校 こう 基 き 機 き 課 か キロ キロ",
    "g": "階 かい 軒 けん", "z": "足 そく",
    "s": "歳 さい 才 さい 冊 さつ 社 しゃ 週間 しゅうかん 週 しゅう 周 しゅう 世紀 せいき 種類 しゅるい 種 しゅ 章 しょう 席 せき 食 しょく 隻 せき 節 せつ 勝 しょう 作 さく 世帯 せたい センチ センチ セント セント",
    "t": "点 てん 頭 とう 通 つう 着 ちゃく 丁目 ちょうめ 体 たい 滴 てき 等 とう 兆 ちょう トン トン",
    "0": "ページ ページ パーセント パーセント ピース ピース セット セット パック パック ポイント ポイント ケース ケース カロリー カロリー ポンド ポンド ステップ ステップ チーム チーム コース コース タイプ タイプ",
}.items():
    _w = _w.split()
    for _i in range(0, len(_w), 2): _JC[_w[_i]] = (_k, _w[_i + 1])
_J_NATIVE = {"切れ": "きれ", "口": "くち", "言": "こと", "箱": "はこ", "袋": "ふくろ", "皿": "さら", "組": "くみ", "晩": "ばん", "部屋": "へや", "粒": "つぶ", "桁": "けた", "通り": "とおり", "束": "たば", "株": "かぶ"}   # 一, 二 -> ひと, ふた
_J_TSU = ["", "ひとつ", "ふたつ", "みっつ", "よっつ", "いつつ", "むっつ", "ななつ", "やっつ", "ここのつ"]
_J_DAY = {1: "ついたち", 2: "ふつか", 3: "みっか", 4: "よっか", 5: "いつか", 6: "むいか", 7: "なのか", 8: "ようか", 9: "ここのか", 10: "とおか", 14: "じゅうよっか", 20: "はつか", 24: "にじゅうよっか",
          17: "じゅうしちにち", 19: "じゅうくにち", 27: "にじゅうしちにち", 29: "にじゅうくにち"}
# Counters that never change themselves. After a number in kana they are written in kana too, so that 三百年 is さんびゃくねん.
_J_OTHER = {"時間": "じかん", "人": "にん", "年": "ねん", "円": "えん", "時": "じ", "月": "がつ", "日": "にち", "畳": "じょう", "つ": "つ", "名": "めい", "羽": "わ", "枚": "まい", "番": "ばん",
            "度": "ど", "台": "だい", "倍": "ばい", "秒": "びょう", "段": "だん", "号": "ごう", "字": "じ", "年生": "ねんせい"}
_JCOUNT = "(" + "|".join({"号": "号(?!室)", "年生": "年生(?!ま)"}.get(c, c) for c in sorted(list(_JC) + list(_J_NATIVE) + list(_J_OTHER), key=len, reverse=True)) + ")"
_J_KANA = {**{c: v[1] for c, v in _JC.items()}, **_J_NATIVE, **_J_OTHER}
_VOICE = {"ほ": "ぼ", "ひ": "び", "は": "ば", "そ": "ぞ", "か": "が", "け": "げ"}
_PLOSIVE = {"ほ": "ぽ", "ひ": "ぴ", "は": "ぱ", "ふ": "ぷ"}
_SMALL = {"いち": "いっ", "ろく": "ろっ", "はち": "はっ", "じゅう": "じゅっ", "ひゃく": "ひゃっ", "びゃく": "びゃっ", "ぴゃく": "ぴゃっ"}


def _ja_group(n):
    """1..9999 -> (kanji, kana, irregular?)"""
    kan = kana = ""; odd = False
    for v, u, r, special in ((1000, "千", "せん", {3: "さんぜん", 8: "はっせん"}), (100, "百", "ひゃく", {3: "さんびゃく", 6: "ろっぴゃく", 8: "はっぴゃく"}), (10, "十", "じゅう", {}), (1, "", "", {})):
        d = n // v % 10
        if not d: continue
        kan += ("" if d == 1 and v > 1 else _JD[d]) + u
        if d in special: kana += special[d]; odd = True
        else: kana += ("" if d == 1 and v > 1 else _JK[d]) + r
    return kan, kana, odd


def _ja_parts(n):
    """-> (text before the last group, kanji, kana, irregular?) of the last group. The text before is final."""
    head = ""
    for v, u in ((10 ** 12, "兆"), (10 ** 8, "億"), (10 ** 4, "万")):
        g = n // v % 10 ** 4
        if not g: continue
        kan, kana, odd = _ja_group(g)
        if g % 1000 == 0 and g // 1000 % 10 == 1 and g < 10000 and n >= 10 ** 7 and kan == "千": kana, odd = "いっせん", True           # 一千万
        if u == "兆" and re.search(r"(いち|はち|じゅう)$", kana): kana = re.sub(r"(いち|はち|じゅう)$", lambda m: _SMALL[m.group()], kana); head += kana + "ちょう"; continue
        head += (kana if odd else kan) + u
    n %= 10 ** 4
    return (head,) + (_ja_group(n) if n else ("", "", False))


def _ja_num(n):
    if not n: return "ゼロ"
    head, kan, kana, odd = _ja_parts(n)
    return head + (kana if odd else kan)


def _ja_count(n, c, first_of_month=False):
    """Number and counter -> (text, irregular?)"""
    if n == 0:
        z = {"時": "れいじ", "度": "れいど", "点": "れいてん", "時間": "ゼロ時間"}.get(c)
        return (z or "ゼロ" + c), True
    head, kan, kana, odd = _ja_parts(n)
    plain = head + (kana + _J_KANA.get(c, c) if odd else kan + c); d = n % 10; r = None
    if c == "つ": return (_J_TSU[n], True) if n < 10 else (plain, odd)
    if c == "日":
        if n == 1 and not first_of_month: return "一日", False
        if n in _J_DAY: return _J_DAY[n], True
        return plain, odd
    if c == "人": r = "ひとり" if n == 1 else "ふたり" if n == 2 else kana[:-2] + "よにん" if d == 4 else None
    elif c == "年" and d == 4: r = kana[:-2] + "よねん"
    elif c == "年生" and d == 4: r = kana[:-2] + "よねんせい"
    elif c == "円" and d == 4: r = kana[:-2] + "よえん"
    elif c == "畳" and d == 4: r = kana[:-2] + "よじょう"
    elif c in ("時", "時間"):
        tail = c.replace("時", "じ").replace("間", "かん")
        if d == 4: r = kana[:-2] + "よ" + tail
        elif d == 9: r = kana[:-3] + "く" + tail
        elif d == 7 and c == "時": r = kana[:-2] + "しち" + tail
    elif c == "月" and n in (4, 7, 9): r = {4: "し", 7: "しち", 9: "く"}[n] + "がつ"
    elif c == "羽" and n % 1000 == 0 and n % 10 ** 4: r = kana + "ば"
    elif c == "歳" and n == 20 or c == "才" and n == 20: r = "はたち"
    elif c in _J_NATIVE:
        base = _J_NATIVE[c]
        if n <= 2: r = ("ひと" if n == 1 else "ふた") + base
        elif base[0] in "きくこけ" and (d == 6 or n % 100 in (10, 20, 30, 40, 50, 60, 70, 80, 90)): r = _small(kana) + base
        elif c == "箱" and (d in (3, 6, 8) or n % 100 == 10): r = (kana if d == 3 else _small(kana)) + "ぱこ"
        elif c == "通り" and n % 100 == 10: r = _small(kana) + base
    elif c in _JC:
        kind, base = _JC[c]; ten = not d and n % 100; hundred = not n % 100 and n % 1000; big = not n % 1000
        shrink = _small(kana)
        if c == "分" and n in (2, 5, 7, 9, 12): r = kana + base                # 五分 is also ごぶ, 二分 にぶん: minutes are spelled out
        elif kind == "0": r = shrink + base if ten else None
        elif kind in "kg":
            eight = d == 8 and c in ("個", "箇")
            if d in (1, 6) and (c, d) != ("キロ", 1) or eight or ten or hundred: r = shrink + base
            elif d == 3 and kind == "g": r = kana + _VOICE[base[0]] + base[1:]
        elif kind in "stz":
            if d in (1, 8) or ten: r = shrink + base
            elif d == 3 and kind == "z": r = kana + _VOICE[base[0]] + base[1:]
        else:                                                               # b and p
            soft = _PLOSIVE[base[0]] + base[1:]
            if d in (1, 6, 8) or ten or hundred: r = shrink + soft
            elif d == 3 or big: r = kana + (_VOICE[base[0]] + base[1:] if kind == "b" else soft)
            elif d == 4 and kind == "p": r = kana + soft
            if big and n % 10 ** 4 == 0: return re.sub(r"万$", "まん", _ja_kana_head(n)) + (_VOICE[base[0]] + base[1:] if kind == "b" else soft), True
    if r is None: return plain, odd
    return head + r, True


def _ja_kana_head(n):
    """10000 -> いちまん: the group in front of 万 in kana, for 一万本 いちまんぼん"""
    g = n // 10 ** 4 % 10 ** 4; big = n - n % 10 ** 8
    return (_ja_num(big) if big else "") + (_ja_group(g)[1] + "まん" if g else "")


def _small(kana):
    for a, b in _SMALL.items():
        if kana.endswith(a): return kana[:-len(a)] + b
    return kana


def _ja_value(s):
    """"2万4800", "三百六十五", "3千" -> int; None when it is not one well-formed number (一二, 万一)."""
    total = group = 0; cur = None; last_big = 10 ** 16; last_unit = 10 ** 4
    for tok in re.findall(r"[0-9][0-9,]*|.", s):
        if tok[0].isdigit() and tok[0] in "0123456789":
            if cur is not None: return None
            cur = int(tok.replace(",", ""))
        elif tok in _KV:
            if cur is not None or tok == "〇": return None
            cur = _KV[tok]
        elif tok in _KU:
            u = _KU[tok]
            if u >= last_unit: return None
            group += (1 if cur is None else cur) * u; cur = None; last_unit = u
        else:
            b = _KG[tok]; g = group + (cur or 0)
            if not g or b >= last_big: return None
            total += g * b; group = 0; cur = None; last_big = b; last_unit = 10 ** 4
    return total + group + (cur or 0)


def _ja_digits(s): return "".join(_JD[int(c)] for c in s if c.isdigit())


def _ja_dec(s, scale=""):
    """3.8 -> 三点八, 1.5 -> いってん五, 0.5 -> れいてん五"""
    a, _, b = s.replace(",", "").partition(".")
    return _ja_count(int(a), "点")[0] + _ja_digits(b) + scale


# Words that only look like number + counter. They keep their kanji.
_J_FIXED = ("三日月 四日市 八日市 五日市 十日町 六本木 三軒茶屋 一軒家 八百屋 八百長 八百万の神 一人前 二人前 二人三脚 一人称 二人称 三人称 三つ編 三つ子 三つ葉 三つ巴 四つ葉 四つ角 四つん 四つ足 八つ当 八つ橋 八つ裂 一言一句 一目 十人十色 十中八九 一長一短 一点張 一期一会 百人一首 一石二鳥 一本気 千本桜 一回忌 "
            "三回忌 七回忌 一回生 二十日大根 四十肩 五十肩 七五三 一足飛 一分の隙 五分の魂 二足のわらじ 一品料理 一口馬 二束三文 三々 三種の神器 一体 一機に 一節 一席 一周忌 一作 一基 一区切 一課 一球入魂 九十九里 一種の 一種独特 一種 四六時中 九分九厘 五分五分 五分刈 二分する 二分し 二分さ 十二分に 三社祭").split()
_J_WORDS = [("真っ二つ", "真っぷたつ"), ("千羽鶴", "せんばづる"), ("一晩中", "ひとばんじゅう"), ("一通り", "ひととおり"), ("二通り", "ふたとおり"), ("一回り", "ひとまわり"), ("二回り", "ふたまわり"), ("一足先", "ひとあし先"), ("一足早", "ひとあし早"), ("一足遅", "ひとあし遅"), ("一目見", "ひとめ見"), ("一目ぼれ", "ひとめぼれ"), ("一目惚れ", "ひとめぼれ"), ("一目で", "ひとめで"), ("一目だけ", "ひとめだけ"),
            ("二、三日", "に、さんにち"), ("二,三日", "に、さんにち"), ("四、五日", "し、ごにち"), ("五、六日", "ご、ろくにち"), ("一、二日", "いち、ににち"), ("二三日", "にさんにち"), ("四五日", "しごにち"), ("五六日", "ごろくにち")]
_J_FIXED_RE = re.compile("|".join(sorted(map(re.escape, _J_FIXED), key=len, reverse=True)))
_J_WORDS_RE = re.compile("(?<![一二三四五六七八九十百千万])(?:" + "|".join(re.escape(a) for a, _ in _J_WORDS) + ")"); _J_WORDS_MAP = dict(_J_WORDS)
_J_TEN_MIN = re.compile(r"も早|も遅|蒸|煮|茹|ゆで|焼(?!け)|炊|置|漬|温め|冷や|混ぜ|加熱|間|後|前|おき|ごと|くらい|ぐらい|ほど|以内|程度|遅|待|だけ|早|ずつ|経|過ぎ|たっ|たて|しか|弱|強|ちょっと|も(?:かか|待|あれば|たて|たっ|経|歩)|ある?けば|歩|休|寝|で(?:着|行|でき|出来|終|戻|来|出|作|炊|焼|届|読|帰|つ[くき]|い[けく]|済|駅|会場|準備|支度)|かか|刻み|単位|延長|[、。!?]?$")
_J_TEN_BEFORE = re.compile(r"(?:あと|たった|ほんの|約|およそ|だいたい|まだ|もう一回|毎日|毎朝|毎晩|朝|徒歩|歩いて|車で|電車で|バスで|から|まで|まであと|時)\Z")
_KNUM = "[一二三四五六七八九十百千万億兆]"
_J_KANJI = re.compile(r"(何|数)?(" + _KNUM + "+)(?:" + _JCOUNT + ")?")
_J_WHAT = {"本": "なんぼん", "匹": "なんびき", "杯": "なんばい", "分": "なんぷん", "泊": "なんぱく", "発": "なんぱつ", "歩": "なんぽ", "票": "なんびょう", "階": "なんがい", "軒": "なんげん", "足": "なんぞく", "百": "なんびゃく", "千": "なんぜん"}
_J_WHAT_RE = re.compile(r"何([本匹杯分泊発歩票階軒足]|[百千](?!万))(?!よろしく|にも|卒)")
_J_BEFORE_BAD = "統単唯均同画逐随専不純第点"


def _ja_kanji(m):
    what, num, c = m.group(1), m.group(2), m.group(3) or ""; t = m.string; at = m.start(2); src = m.group(); rest = t[m.end():]
    if len(num) == 1 and num not in "一二三四五六七八九十百千": return src
    fixed = _J_FIXED_RE.match(t, at)
    if fixed and not what: return src
    prev = t[at - 1] if at else ""
    if prev in _J_BEFORE_BAD and prev:
        if prev == "点" and re.search(r"[一二三四五六七八九十百千万ロ]点\Z", t[:at]) or prev not in "第点": return src
    if re.search(r"(?:れいてん|ってん)\Z", t[max(0, at - 4):at]): return src
    if c == "分" and re.match(r"の" + _KNUM + r"|咲|袖|丈|目", rest): return src
    if c == "回" and rest[:1] == "り": return src
    if c == "点" and re.match(_KNUM + "|ゼロ", rest) and num[-1] not in "一八十": return src
    if num == "十" and c == "分" and not what and not (_J_TEN_MIN.match(rest) and not t[:at].endswith(("もう", "は", "が", "も", "に")) or _J_TEN_BEFORE.search(t[:at])): return src
    if c == "通" and rest[:1] in "り学" or c == "週" and rest[:1] == "末" or c == "社" and rest[:1] == "会" or c == "点" and rest[:1] == "検" or c == "体" and rest[:1] in "何育": c = ""; src_c = m.group(3)
    else: src_c = ""
    if c == "組" and prev in "年" and prev: return src
    if c == "月" and rest[:1] == "曜": return src
    n = _ja_value(num)
    if n is None: return src
    if c: out, odd = _ja_count(n, c, _ja_first(t, at))
    else: head, kan, kana, odd = _ja_parts(n); out = head + (kana if odd else kan); odd = odd or "いっせん" in head or bool(re.search("[ぁ-ん]", head))
    if not odd and not re.search("[ぁ-ん]", out.replace(c, "") if c else out): return src
    return ("なん" if what == "何" else what or "") + out + src_c


def _ja_first(t, at):
    """Is this 一日 the first of the month?"""
    return bool(re.search(r"(?:月|月の|がつ)\Z", t[max(0, at - 3):at])) and not re.search(r"[かカヶケ]月の?\Z", t[max(0, at - 4):at])


_JN = r"[0-9][0-9,]*(?:\.[0-9]+)?(?:[百千万億兆]+[0-9]*)*"
_JA_UNIT = {"km/h": "キロ", "km^2": "平方キロ", "m^2": "平方メートル", "cm^2": "平方センチ", "m^3": "立方メートル", "m/s": "メートル毎秒", "km": "キロ", "cm": "センチ", "mm": "ミリ", "kg": "キロ", "mg": "ミリグラム", "ml": "ミリリットル", "mL": "ミリリットル", "min": "分", "kcal": "キロカロリー",
            "GB": "ギガバイト", "MB": "メガバイト", "TB": "テラバイト", "KB": "キロバイト", "kWh": "キロワットアワー", "kW": "キロワット", "mAh": "ミリアンペアアワー", "GHz": "ギガヘルツ", "MHz": "メガヘルツ", "kHz": "キロヘルツ", "Hz": "ヘルツ", "dB": "デシベル", "Mbps": "メガビーピーエス", "mph": "マイル", "lbs": "ポンド", "lb": "ポンド", "oz": "オンス", "ft": "フィート",
            "m": "メートル", "g": "グラム", "L": "リットル", "l": "リットル", "h": "時間", "s": "秒", "W": "ワット", "V": "ボルト"}
_JA_CUR = {"$": "ドル", "€": "ユーロ", "£": "ポンド", "¥": "円", "₩": "ウォン"}
_JA_LETTER = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ オー ピー キュー アール エス ティー ユー ブイ ダブリュー エックス ワイ ゼット".split()))
_JA_LATIN = {"NASA": "ナサ", "NATO": "ナトー", "JAXA": "ジャクサ", "UNESCO": "ユネスコ", "UNICEF": "ユニセフ", "FIFA": "フィファ", "IKEA": "イケア", "LEGO": "レゴ", "AIDS": "エイズ", "ASEAN": "アセアン", "SIM": "シム", "PIN": "ピン", "RAM": "ラム", "GIF": "ジフ", "JPEG": "ジェイペグ", "OK": "オーケー", "TV": "テレビ", "LINE": "ライン",
             "WIFI": "ワイファイ", "WI-FI": "ワイファイ", "COVID": "コビッド", "TOEIC": "トーイック", "TOEFL": "トーフル", "IPHONE": "アイフォーン", "IPAD": "アイパッド", "YOUTUBE": "ユーチューブ", "GOOGLE": "グーグル", "APP": "アプリ", "EMAIL": "イーメール", "VS": "対", "NO": "ノー", "OFF": "オフ", "ON": "オン", "SALE": "セール", "NEW": "ニュー", "ZOOM": "ズーム"}
_JA_LATIN_LOWER = {"OK", "WIFI", "WI-FI", "IPHONE", "IPAD", "YOUTUBE", "GOOGLE", "VS", "ZOOM", "EMAIL", "LINE"}
_JA_SPECIAL = [("3D", "スリーディー"), ("2D", "ツーディー"), ("5G", "ファイブジー"), ("4G", "フォージー"), ("4K", "よんケー"), ("8K", "はちケー"), ("1LDK", "ワンエルディーケー"), ("2LDK", "ツーエルディーケー"), ("3LDK", "スリーエルディーケー"), ("1K", "ワンケー"), ("1DK", "ワンディーケー"), ("2DK", "ツーディーケー"), ("MP3", "エムピースリー"), ("MP4", "エムピーフォー"), ("No.1", "ナンバーワン"), ("NO.1", "ナンバーワン")]
_JA_SPECIAL_RE = re.compile(r"(?<![A-Za-z0-9.])(?:" + "|".join(re.escape(a) for a, _ in _JA_SPECIAL) + r")(?![A-Za-z0-9]|\.[0-9])"); _JA_SPECIAL_MAP = dict(_JA_SPECIAL)
_JA_SCORE = re.compile(r"(?:スコア|試合|勝|負|対戦|比率|割合|リード|得点)[^。!?]{0,8}\Z")
_JA_CODE = re.compile(r"(?:番号|コード|暗証|パスワード|内線|ナンバー|ID|下[三四五六]桁|型番|品番|電話|ダイヤル|便名|号室は)(?:[はがの::、\s]|って|下[三四五六]桁)*\Z")


def _ja_any(s, c=""):
    """A digit token with an optional counter -> text"""
    if "." in s:
        m = re.match(r"([0-9,]+\.[0-9]+)(.*)", s); body = _ja_dec(m.group(1), m.group(2))
        return body + c
    if len(s) > 1 and s[0] == "0" and s.isdigit(): return _ja_digits(s) + c
    n = _ja_value(s)
    if n is None or n >= 10 ** 16: return _ja_digits(s) + c
    return _ja_count(n, c)[0] if c else _ja_num(n)


def _ja_plain(m):
    s, c = m.group(1), m.group(2) or ""; t = m.string; before, rest = t[max(0, m.start() - 14):m.start()], t[m.end():]
    if c == "月" and rest[:1] == "曜" or c == "通" and rest[:1] == "学" or c == "社" and rest[:1] == "会" or c == "日" and rest[:1] == "本" or c == "人" and rest[:1] == "気": return _ja_any(s) + c
    if c == "人" and rest[:1] == "前" or c == "組" and before[-1:] == "年" or c == "軒" and rest[:1] == "家": return _ja_kan(s) + c
    if c == "回" and rest[:1] == "り" and s in "12": return ("ひと" if s == "1" else "ふた") + "まわ"
    if not c and s.isdigit() and len(s) >= 3 and (_JA_CODE.search(before) and not re.match(r"[名枚台度番号倍秒]", rest) or len(s) >= 6 and not s.endswith("00") and not re.match(r"[ァ-ヶ一-鿿]", rest)): return _ja_digits(s)
    if not c and s.isdigit() and len(s) in (3, 4) and re.match(r"号室|便", rest): return _ja_digits(s)
    if c == "日": return _ja_count(_ja_value(s) or 0, c, _ja_first(t, m.start()))[0] if "." not in s else _ja_any(s, c)
    if not c and rest[:1] == "度" and s == "0": return "れい"
    if not c and s.isdigit() and s != "0" and re.match(r"[番名枚台倍度秒割号位段]", rest): return _ja_num(int(s))
    return _ja_any(s, c)


def _ja_kan(s):
    n = _ja_value(s)
    if n is None or n == 0: return _ja_digits(s)
    head, kan, kana, odd = _ja_parts(n); return head + kan


def _ja_span(m):
    a, b, c = m.group(1), m.group(2), m.group(3) or ""
    if not c and (_JA_SCORE.search(m.string[:m.start()]) or re.match(r"(?:の|で)?(?:勝|負|敗|終わ|引き分|リード|先制|逆転|同点)", m.string[m.end():])): return _ja_any(a) + "対" + _ja_any(b)
    both = c in ("日", "時", "月", "階", "つ") or c == "人" and a in ("1", "2")
    return (_ja_count(_ja_value(a) or 0, c, True)[0] if both and "." not in a else _ja_any(a)) + "から" + _ja_any(b, c)


def _ja_clock(h, mi, sec=None):
    return _ja_count(int(h), "時")[0] + ("半" if int(mi) == 30 and not sec else _ja_count(int(mi), "分")[0] if int(mi) or sec else "") + (_ja_any(str(int(sec))) + "秒" if sec else "")


def _ja_time(m):
    if _JA_SCORE.search(m.string[:m.start()]): return _ja_any(m.group(2)) + "対" + _ja_any(str(int(m.group(3))))
    ap = (m.group(1) or m.group(5) or "").lower()
    return ("午前" if ap[:1] == "a" else "午後" if ap else "") + _ja_clock(m.group(2), m.group(3), m.group(4))


def _ja_date(y, mo, d): return (_ja_count(int(y), "年")[0] if y else "") + _ja_count(int(mo), "月")[0] + _ja_count(int(d), "日", True)[0]


def _ja_slash(m):
    a, b, c = m.group(1), m.group(2), m.group(3); x, y = int(a), int(b)
    if c: return _ja_date(_full_year(c), a, b) if _date_ok(x, y) else _ja_date(_full_year(c), b, a) if _date_ok(y, x) else m.group().replace("/", " ")
    dated = re.match(r"\s*(?:、[月火水木金土日]曜|まで|から|締|〆|に(?!な)|の[朝昼夜])", m.string[m.end():])
    if _date_ok(x, y) and (dated or not (x < y and y in _COMMON_DEN)): return _ja_date("", a, b)
    return _ja_kan(b) + "分の" + _ja_num(x)


def _ja_money(m):
    sign, a, b, scale = m.group(1), m.group(2), m.group(3), m.group(4) or ""; u = _JA_CUR[sign[-1]]
    if b: return _ja_any(a) + "から" + _ja_any(b + scale, u)
    if "." in a and sign[-1] in "$€" and not scale and len(a.partition(".")[2]) == 2:
        w, _, p = a.partition("."); return (_ja_any(w, u) if int(w.replace(",", "")) else "") + (_ja_any(str(int(p)), "セント") if int(p) else "")
    return _ja_any(a + scale, u) if "." not in a else _ja_dec(a, scale) + u


def _ja_unit(m):
    neg, a, b, u = m.group(1), m.group(2), m.group(3), m.group(4); w = _JA_UNIT[u]
    out = ("マイナス" if neg else "") + (_ja_any(a) + "から" if b else "") + _ja_any(b or a, w)
    if u in ("km/h", "mph") and not re.search(r"時速[^0-9]{0,3}\Z", m.string[:m.start()]): out = "時速" + out
    return out


def _ja_code(m):
    a, d, z = m.group(1), m.group(2), m.group(3)
    body = _ja_digits(d) if len(d) > 1 and "." not in d else _ja_any(d)
    return a + body + z if a.isupper() else a + " " + _ja_any(d) + z


def _ja_phone(m): return ("プラス" if m.group()[0] == "+" else "") + "の".join(_ja_digits(g) for g in re.findall(r"[0-9]+", m.group()))


_JB = r"(?<![0-9])(?<![0-9][.,])"
_JNEG = r"((?<![A-Za-z0-9.)])-)?"
_JA_RULES = [(re.compile(p), f) for p, f in [
    (r"(?<![0-9])([0-9]{4})[-/.]([0-9]{1,2})[-/.]([0-9]{1,2})(?![0-9]|[-/.][0-9])", lambda m: _ja_date(*m.groups()) if _date_ok(int(m.group(2)), int(m.group(3))) else m.group().replace("-", " ").replace("/", " ")),
    (r"(?<![0-9-])(?<![0-9][.,])(?:\+[0-9]{1,3}[ -]?)?[0-9]{2,4}(?:[- ][0-9]{2,4}){2}(?![0-9-])|(?<![0-9-])(?<![0-9][.,])[0-9]{3}-[0-9]{4}(?![0-9-])|(?<![0-9-])(?<![0-9][.,])0[5789]0[0-9]{8}(?![0-9])", _ja_phone),
    (r"(?:([AaPp])\.?[Mm]\.?\s?)?(?<![0-9:.])([01]?[0-9]|2[0-9]):([0-5][0-9])(?::([0-5][0-9]))?(?![0-9:])(?:\s?([AaPp])\.?\s?[Mm]\b\.?)?", _ja_time),
    (r"(?<![0-9:.])(1[0-2]|[1-9])\s?([AaPp])(?:\.\s?[Mm]\.?|[Mm]\b)", lambda m: ("午前" if m.group(2) in "aA" else "午後") + _ja_count(int(m.group(1)), "時")[0]),
    (r"([0-9]+)\s?:\s?([0-9]+)", lambda m: _ja_any(m.group(1)) + "対" + _ja_any(m.group(2))),
    (r"((?:US|HK|A)?[$€£¥₩]) ?(" + _N + r")(?:\s?[-~]\s?[$€£¥₩]?(" + _N + r"))?\s?([万億]+)?円?", _ja_money),
    (_JB + "(" + _N + r")\s?([€£])", lambda m: _ja_any(m.group(1), _JA_CUR[m.group(2)])),
    (_JB + _JNEG + "(" + _JN + r")%?(?:\s?[-~]\s?(" + _JN + r"))?\s?%", lambda m: ("マイナス" if m.group(1) else "") + (_ja_any(m.group(2)) + "から" if m.group(3) else "") + _ja_any(m.group(3) or m.group(2), "パーセント")),
    (_JB + _JNEG + "(" + _N + r")(?:\s?[-~]\s?(" + _N + r"))?\s?°\s?([CF])?(?![A-Za-z])", lambda m: ("華氏" if m.group(4) == "F" else "") + ("マイナス" if m.group(1) else "") + (_ja_any(m.group(2)) + "から" if m.group(3) else "") + _ja_any(m.group(3) or m.group(2), "度")),
    (_JB + _JNEG + "(" + _N + r")(?:\s?[-~]\s?(" + _N + r"))?\s?(" + "|".join(re.escape(u) for u in sorted(_JA_UNIT, key=len, reverse=True)) + r")(?![A-Za-z0-9^/])", _ja_unit),
    (r"(?<![0-9/.])([0-9]+)[ と]([0-9]{1,2})/([0-9]{1,2})(?![0-9/])", lambda m: _ja_num(int(m.group(1))) + "と" + _ja_kan(m.group(3)) + "分の" + _ja_num(int(m.group(2)))),
    (r"(?<![0-9/.])([0-9]{1,4})/([0-9]{1,4})(?:/([0-9]{4}|[0-9]{2}))?(?![0-9/])", _ja_slash),
    (r"([0-9]+)分の(?=[0-9])", lambda m: _ja_kan(m.group(1)) + "分の"),
    (r"\b[vV](?:er\.?)?([0-9]+(?:\.[0-9]+)*)", lambda m: "バージョン" + "点".join(_ja_num(int(p)) for p in m.group(1).split("."))),
    (r"(?<![0-9.])[0-9]+(?:\.[0-9]+){2,}", lambda m: "点".join(_ja_num(int(p)) for p in m.group().split("."))),
    (r"(?<![0-9])([0-9]+)(?:st|nd|rd|th)\b", lambda m: _ja_num(int(m.group(1))) + "番目"),
    (r"(?:#|[Nn][Oo]\.) ?([0-9]+)", lambda m: "ナンバー" + _ja_any(m.group(1))),
    (r"([A-Za-z]+)-?([0-9]+(?:\.[0-9]+)?)([A-Z]{0,2})(?![A-Za-z])", _ja_code),
    (r"(?<=[A-Za-z0-9])-(?=[0-9]+-[0-9])", "の"),
    (r"(?<![0-9])2\s?[、,-]\s?3日(?!本)", "に、さんにち"), (r"(?<![0-9])4\s?[、,]\s?5日(?!本)", "し、ごにち"), (r"(?<![0-9])5\s?[、,]\s?6日(?!本)", "ご、ろくにち"),
    (_JB + "(" + _JN + r")\s?[-~]\s?(" + _JN + ")" + _JCOUNT + r"?(?![0-9]|\s?=)", _ja_span),
    (r"(?<=[0-9])\s?[x×*]\s?(?=[0-9])", "かける"), (r"(?<=[0-9])\s?÷\s?(?=[0-9])", "割る"), (r"(?<=[0-9])\s?-\s?(?=" + _N + r"\s?=)", "引く"), (r"(?<=[0-9])\s?\+\s?(?=[0-9])", "足す"),
    (r"\^2", "の二乗"), (r"\^3", "の三乗"), (r"\^(?=[0-9])", "の"), (r"~\s?(?=[0-9])", "約"),
    (r"(?<![A-Za-z0-9])-(?=[0-9])", "マイナス"), (r"(?<=[A-Za-z0-9])-(?=[0-9])", "の"),
    ("(" + _JN + ")" + _JCOUNT + "?", _ja_plain), ("[0-9]+", lambda m: _ja_digits(m.group()))]]
_JA_SYMBOLS = [(re.compile(p), r) for p, r in [
    (r"#(?=[^\s#])", "ハッシュタグ"), (r"\s*&\s*", "アンド"), (r"\s*=+\s*", "は"), (r"\bC\+\+", "シープラスプラス"), (r"\s*\+\s*", "プラス"), (r"\s*@\s*", "アット"), (r"\s*×\s*", "かける"), (r"\s*÷\s*", "割る"), (r"%", "パーセント"), (r"±\s*", "プラスマイナス"), (r"\s*≈\s*", "約"),
    (r"\s*(?:->|=>|→|⇒|➡)\s*", "、"), (r"\s*<\s*", "小なり"), (r"\s*>\s*", "大なり"), (r"°C?", "度"), (r"\$", "ドル"), (r"¥", "円"), (r"(?<=[\u3040-\u30ff\u4e00-\u9fff])/(?=[\u3040-\u30ff\u4e00-\u9fff])", "、")]]
_JA_ABBR = [(re.compile(p), r) for p, r in [(r"\bDr\.?(?= ?[A-Z\u3040-\u9fff])", "ドクター"), (r"\bMr\.?(?= ?[A-Z\u3040-\u9fff])", "ミスター"), (r"\bMrs\.?(?= ?[A-Z\u3040-\u9fff])", "ミセス"), (r"\bMs\.?(?= ?[A-Z\u3040-\u9fff])", "ミズ"), (r"\bSt\.(?= ?[A-Z\u3040-\u9fff])", "セント"),
                                            (r"[、,]?\s*\betc\.?(?![a-z])", "など"), (r"\be\.g\.,?\s*", "例えば"), (r"\bi\.e\.,?\s*", "つまり"), (r"(?<![A-Za-z])(?:vs|VS)\.?(?![A-Za-z])", "対")]]
_J_WEEK = re.compile(r"(?<=[日か0-9])\s?\(([月火水木金土日祝])(?:曜日?)?(?:・?祝)?\)")


def _ja_latin(m):
    w = m.group(); u = w.upper()
    if u in _JA_LATIN and (w == u or u in _JA_LATIN_LOWER): return _JA_LATIN[u]
    if w == u and len(w) <= 5 and w.isalpha(): return "".join(_JA_LETTER[c] for c in w)
    if len(w) > 2 and w[-1] == "s" and w[:-1].isupper() and len(w) <= 5: return "".join(_JA_LETTER[c] for c in w[:-1]) + "ズ"
    return w


def _ja(t):
    if re.search(r"[ヵヶケカ箇ヵ]", t): t = re.sub(r"(?<=[0-9一二三四五六七八九十百千何数])(?:[ヵヶケ]|カ(?=[月所国条年])|箇(?=[月所国条年]))(?=[月所国条年])", "か", t)
    has_digit = any("0" <= c <= "9" for c in t)
    if re.search(r"[A-Za-z]", t):
        for p, r in _JA_ABBR: t = p.sub(r, t)
        t = _EN_DOTTED.sub(lambda m: m.group().replace(".", ""), t)
        if has_digit: t = _JA_SPECIAL_RE.sub(lambda m: _JA_SPECIAL_MAP[m.group()], t)
    if "~" in t or "-" in t:
        t = re.sub(r"(?<=[0-9一二三四五六七八九十半])(時|時半|分|日|月|年|円|人|階|歳|度|%|か月|週間|時間)\s?[~-]\s?(?=[0-9一二三四五六七八九十]|$|[、。,.!?)]|午|翌)", r"\1から", t)
        t = re.sub(r"(?<=[0-9]時半)\s?[~-]\s?(?=[0-9]|$|[、。,.!?)])", "から", t)
        t = re.sub(r"(:[0-5][0-9])\s?[~-]\s?(?=[0-9]|$|[、。,.!?)])", r"\1から", t)
        t = re.sub(r"(?<=[月火水木金土日])\s?[~-]\s?(?=[月火水木金土日](?:曜|$|[、。の]))", "から", t)
    if "(" in t: t = _J_WEEK.sub(lambda m: "、" + ("祝日" if m.group(1) == "祝" else m.group(1) + "曜日") + "、", t)
    if has_digit:
        t = _SPACED_DIGITS.sub(lambda m: _ja_digits(m.group()), t)
        t = _ZH_HM.sub(r"\1時間\2分", t)
        for p, f in _JA_RULES: t = p.sub(f, t)
    if re.search(r"[#&=+@×÷%±≈→⇒➡<>$¥°/]", t):
        for p, r in _JA_SYMBOLS: t = p.sub(r, t)
    if re.search(r"[A-Za-z]", t): t = re.sub(r"[Ww][Ii]-[Ff][Ii]|[A-Za-z]+", _ja_latin, t)
    t = _J_WORDS_RE.sub(lambda m: _J_WORDS_MAP[m.group()], t)
    t = _J_KANJI.sub(_ja_kanji, t)
    if "何" in t: t = _J_WHAT_RE.sub(lambda m: _J_WHAT[m.group(1)], t)
    if "・" in t: t = re.sub(r"(?<=[ァ-ヶー])・(?=[ァ-ヶ])", "", t); t = re.sub(r"・(?!・)", "、", t) if "・・" not in t else t
    if "ーーー" in t: t = re.sub(r"ー{3,}", "ーー", t)
    return _cj_last(t.replace(",", "、"), "、", _JA_LAST)


# ====================================================================================================================
_LANG = {"en": _en, "ja": _ja, "zh": _zh}
_ANY_DIGIT = re.compile(r"[0-9]")


def normalize(text, lang):
    """Written text -> text that is easy to read aloud. lang: "en", "ja" or "zh"."""
    f = _LANG[lang]; before = text
    for _ in range(6):                                                      # a changed line is read again until nothing changes
        out = f(_first(before, lang))
        if out == before: break
        if _ANY_DIGIT.search(out):                                          # safety net: nothing may leave with a digit in it
            out = f(_ANY_DIGIT.sub(lambda m: " " + _ONES[int(m.group())] + " " if lang == "en" else (_ZD if lang == "zh" else _JD)[int(m.group())], out))
        before = out
    return out


if __name__ == "__main__":
    import sys
    lang = sys.argv[1] if len(sys.argv) > 1 else "en"
    for line in sys.stdin: print(normalize(line.rstrip("\n"), lang))
