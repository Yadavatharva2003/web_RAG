import re
from html import unescape

NAVIGATION_PATTERNS = [
    r"Back to top",
    r"Previous",
    r"Next",
    r"Search",
    r"Menu",
    r"Home",
    r"Skip to content",
    r"Toggle navigation",
]

NOISE_PATTERNS = [
    r"Cookie Policy",
    r"Privacy Policy",
    r"Terms of Service",
    r"All rights reserved",
    r"Copyright.*",
]

URL_ONLY_PATTERN = r"^https?://[^\s]+$"


def normalize_whitespace(text: str) -> str:

    text = text.replace("\r\n", "\n")

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    return text.strip()


def remove_noise_patterns(text: str) -> str:

    patterns = (
        NAVIGATION_PATTERNS
        + NOISE_PATTERNS
    )

    for pattern in patterns:

        text = re.sub(
            pattern,
            "",
            text,
            flags=re.IGNORECASE
        )

    return text


def remove_duplicate_lines(text: str) -> str:

    seen = set()

    cleaned_lines = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        key = line.lower()

        if key in seen:
            continue

        seen.add(key)

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def remove_short_lines(
    text: str,
    min_length: int = 10
) -> str:

    lines = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        if len(line) < min_length:
            continue

        if re.match(
            URL_ONLY_PATTERN,
            line
        ):
            continue

        lines.append(line)

    return "\n".join(lines)
def remove_html_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)

def decode_html_entities(text: str) -> str:
    return unescape(text)

def remove_log_lines(text: str) -> str:

    lines = []

    for line in text.splitlines():

        line = line.strip()

        if line.startswith("INFO "):
            continue

        lines.append(line)

    return "\n".join(lines)

def remove_log_lines(text: str) -> str:

    cleaned = []

    for line in text.splitlines():

        line = line.strip()

        if line.startswith("INFO "):
            continue

        if line.startswith("DEBUG "):
            continue

        if line.startswith("WARNING "):
            continue

        cleaned.append(line)

    return "\n".join(cleaned)

def is_toc_chunk(text: str) -> bool:

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        return False

    short_lines = sum(
        1
        for line in lines
        if len(line.split()) <= 5
    )

    return short_lines / len(lines) > 0.7

def clean_text(text: str) -> str:
    text = decode_html_entities(text)

    text = remove_html_tags(text)

    text = remove_log_lines(text)

    text = normalize_whitespace(text)

    text = remove_noise_patterns(text)

    text = remove_log_lines(text)

    text = remove_duplicate_lines(text)

    text = remove_short_lines(text)

    text = normalize_whitespace(text)

    return text