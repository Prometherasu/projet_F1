import re
import unicodedata
from typing import Optional


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text


RACE_ALIASES = {
    # China
    "chine": "Chinese Grand Prix",
    "china": "Chinese Grand Prix",
    "gp de chine": "Chinese Grand Prix",
    "grand prix de chine": "Chinese Grand Prix",
    "chinese gp": "Chinese Grand Prix",
    "chinese grand prix": "Chinese Grand Prix",
    "shanghai": "Chinese Grand Prix",

    # Australia
    "australie": "Australian Grand Prix",
    "australia": "Australian Grand Prix",
    "gp d'australie": "Australian Grand Prix",
    "grand prix d'australie": "Australian Grand Prix",
    "australian gp": "Australian Grand Prix",
    "australian grand prix": "Australian Grand Prix",
    "melbourne": "Australian Grand Prix",

    # Bahrain
    "bahrein": "Bahrain Grand Prix",
    "bahrain": "Bahrain Grand Prix",
    "gp de bahrein": "Bahrain Grand Prix",
    "grand prix de bahrein": "Bahrain Grand Prix",
    "bahrain gp": "Bahrain Grand Prix",
    "bahrain grand prix": "Bahrain Grand Prix",
    "sakhir": "Bahrain Grand Prix",

    # Japan
    "japon": "Japanese Grand Prix",
    "japan": "Japanese Grand Prix",
    "gp du japon": "Japanese Grand Prix",
    "grand prix du japon": "Japanese Grand Prix",
    "japanese gp": "Japanese Grand Prix",
    "japanese grand prix": "Japanese Grand Prix",
    "suzuka": "Japanese Grand Prix",

    # Monaco
    "monaco": "Monaco Grand Prix",
    "gp de monaco": "Monaco Grand Prix",
    "grand prix de monaco": "Monaco Grand Prix",
    "monaco gp": "Monaco Grand Prix",
    "monaco grand prix": "Monaco Grand Prix",

    # Spain
    "espagne": "Spanish Grand Prix",
    "spain": "Spanish Grand Prix",
    "gp d'espagne": "Spanish Grand Prix",
    "grand prix d'espagne": "Spanish Grand Prix",
    "spanish gp": "Spanish Grand Prix",
    "spanish grand prix": "Spanish Grand Prix",
    "barcelone": "Spanish Grand Prix",
    "barcelona": "Spanish Grand Prix",
    "catalunya": "Spanish Grand Prix",

    # Canada
    "canada": "Canadian Grand Prix",
    "gp du canada": "Canadian Grand Prix",
    "grand prix du canada": "Canadian Grand Prix",
    "canadian gp": "Canadian Grand Prix",
    "canadian grand prix": "Canadian Grand Prix",
    "montreal": "Canadian Grand Prix",
    "montréal": "Canadian Grand Prix",

    # Great Britain
    "angleterre": "British Grand Prix",
    "royaume uni": "British Grand Prix",
    "uk": "British Grand Prix",
    "great britain": "British Grand Prix",
    "britain": "British Grand Prix",
    "gp de grande bretagne": "British Grand Prix",
    "grand prix de grande bretagne": "British Grand Prix",
    "british gp": "British Grand Prix",
    "british grand prix": "British Grand Prix",
    "silverstone": "British Grand Prix",

    # Belgium
    "belgique": "Belgian Grand Prix",
    "belgium": "Belgian Grand Prix",
    "gp de belgique": "Belgian Grand Prix",
    "grand prix de belgique": "Belgian Grand Prix",
    "belgian gp": "Belgian Grand Prix",
    "belgian grand prix": "Belgian Grand Prix",
    "spa": "Belgian Grand Prix",
    "spa-francorchamps": "Belgian Grand Prix",

    # Italy / Monza
    "italie": "Italian Grand Prix",
    "italy": "Italian Grand Prix",
    "gp d'italie": "Italian Grand Prix",
    "grand prix d'italie": "Italian Grand Prix",
    "italian gp": "Italian Grand Prix",
    "italian grand prix": "Italian Grand Prix",
    "monza": "Italian Grand Prix",

    # Singapore
    "singapour": "Singapore Grand Prix",
    "singapore": "Singapore Grand Prix",
    "gp de singapour": "Singapore Grand Prix",
    "grand prix de singapour": "Singapore Grand Prix",
    "singapore gp": "Singapore Grand Prix",
    "singapore grand prix": "Singapore Grand Prix",

    # USA / Austin
    "etats unis": "United States Grand Prix",
    "etats-unis": "United States Grand Prix",
    "usa": "United States Grand Prix",
    "united states": "United States Grand Prix",
    "gp des etats unis": "United States Grand Prix",
    "grand prix des etats unis": "United States Grand Prix",
    "united states gp": "United States Grand Prix",
    "united states grand prix": "United States Grand Prix",
    "austin": "United States Grand Prix",

    # Mexico
    "mexique": "Mexico City Grand Prix",
    "mexico": "Mexico City Grand Prix",
    "gp du mexique": "Mexico City Grand Prix",
    "grand prix du mexique": "Mexico City Grand Prix",
    "mexico gp": "Mexico City Grand Prix",
    "mexico city gp": "Mexico City Grand Prix",
    "mexico city grand prix": "Mexico City Grand Prix",

    # Brazil / Sao Paulo
    "bresil": "São Paulo Grand Prix",
    "brezil": "São Paulo Grand Prix",
    "brazil": "São Paulo Grand Prix",
    "sao paulo": "São Paulo Grand Prix",
    "são paulo": "São Paulo Grand Prix",
    "interlagos": "São Paulo Grand Prix",

    # Abu Dhabi
    "abu dhabi": "Abu Dhabi Grand Prix",
    "gp d'abu dhabi": "Abu Dhabi Grand Prix",
    "grand prix d'abu dhabi": "Abu Dhabi Grand Prix",
    "abu dhabi gp": "Abu Dhabi Grand Prix",
    "abu dhabi grand prix": "Abu Dhabi Grand Prix",
    "yas marina": "Abu Dhabi Grand Prix",
}


def canonicalize_race_name(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    normalized = normalize_text(value)
    return RACE_ALIASES.get(normalized, value.strip())


def detect_race_name_from_question(question: str) -> Optional[str]:
    q = normalize_text(question)
    for alias in sorted(RACE_ALIASES.keys(), key=len, reverse=True):
        if alias in q:
            return RACE_ALIASES[alias]
    return None


def extract_year(question: str) -> Optional[int]:
    match = re.search(r"\b(20\d{2})\b", question)
    if match:
        return int(match.group(1))
    return None


def extract_round(question: str) -> Optional[int]:
    patterns = [
        r"\bround\s+(\d+)\b",
        r"\bmanche\s+(\d+)\b",
        r"\bround number\s+(\d+)\b",
        r"\bafter round\s+(\d+)\b",
        r"\bapres la manche\s+(\d+)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, normalize_text(question))
        if match:
            return int(match.group(1))
    return None




def infer_target_from_question(question: str) -> Optional[str]:
    q = normalize_text(question)

    season_summary_keywords = [
        "season summary", "summary of the season", "summarize the season",
        "resume la saison", "resumer la saison", "bilan de la saison",
        "analyse la saison", "analyser la saison", "summary saison"
    ]

    race_summary_keywords = [
        "race summary", "summarize the race", "summarize the gp",
        "resume le gp", "resumer le gp", "resume la course", "resumer la course",
        "summary du gp", "bilan du gp", "analyse du gp"
    ]

    next_race_keywords = [
        "next race", "next grand prix", "upcoming race",
        "prochaine course", "prochain gp", "prochain grand prix"
    ]

    driver_keywords = [
        "driver standings", "drivers standings", "driver standing",
        "pilots standings", "pilot standings",
        "classement pilotes", "classement pilote",
        "standing pilote", "standings pilote",
        "championship drivers", "driver ranking", "classement du championnat pilote"
    ]

    constructor_keywords = [
        "constructor standings", "constructors standings", "constructor standing",
        "team standings", "teams standings", "team standing",
        "classement constructeurs", "classement constructeur",
        "classement ecuries", "classement equipes",
        "constructor ranking", "team ranking"
    ]

    for kw in season_summary_keywords:
        if kw in q:
            return "season_summary"

    for kw in race_summary_keywords:
        if kw in q:
            return "race_summary"

    for kw in next_race_keywords:
        if kw in q:
            return "next_race"

    for kw in driver_keywords:
        if kw in q:
            return "driver_standings"

    for kw in constructor_keywords:
        if kw in q:
            return "constructor_standings"

    return None