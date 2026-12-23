"""Bilingual (English/Urdu) risk-communication messages.

These are plain-language explanations of a prototype probability estimate.
They are deliberately worded as *heavy-rain* guidance, never as an official
flood warning, and they always carry that disclaimer.
"""

from __future__ import annotations

from src.features import risk_band

_BAND_TEXT = {
    "low": {
        "en": "Low chance of heavy rain",
        "ur": "تیز بارش کا امکان کم ہے",
        "advice_en": "No special preparation suggested by this prototype.",
        "advice_ur": "اس پروٹوٹائپ کے مطابق کوئی خاص تیاری درکار نہیں۔",
    },
    "moderate": {
        "en": "Moderate chance of heavy rain",
        "ur": "تیز بارش کا درمیانہ امکان ہے",
        "advice_en": (
            "Keep an eye on official weather updates and avoid waterlogged "
            "routes if rain intensifies."
        ),
        "advice_ur": (
            "سرکاری موسمی اطلاعات پر نظر رکھیں اور بارش تیز ہو تو "
            "پانی بھرے راستوں سے گریز کریں۔"
        ),
    },
    "high": {
        "en": "High chance of heavy rain",
        "ur": "تیز بارش کا زیادہ امکان ہے",
        "advice_en": (
            "Consider postponing non-essential travel through low-lying or "
            "poorly drained areas and follow official guidance."
        ),
        "advice_ur": (
            "نشيبی یا نکاسی آب کے مسائل والے علاقوں میں غیر ضروری سفر "
            "مؤخر کرنے پر غور کریں اور سرکاری ہدایات پر عمل کریں۔"
        ),
    },
}


def alert_messages(location: str, probability: float, target_date: str) -> dict:
    """Return English and Urdu messages for one prediction."""
    band = risk_band(probability)
    text = _BAND_TEXT[band]
    pct = f"{probability * 100:.1f}"
    return {
        "risk_band": band,
        "en": (
            f"{text['en']} in {location} on {target_date} "
            f"(prototype estimate: {pct}%). {text['advice_en']} "
            "This is not an official flood warning."
        ),
        "ur": (
            f"{location} میں {target_date} کو {text['ur']} "
            f"(پروٹوٹائپ اندازہ: {pct}٪)۔ {text['advice_ur']} "
            "یہ کوئی سرکاری سیلاب وارننگ نہیں ہے۔"
        ),
    }
