
import re
from datetime import datetime

from reward_functions import (
    valid_json,
    no_repetition,
    parse_json,
    REQUIRED_FIELDS
)


# Map alternative model-generated keys to our required field names.
FIELD_ALIASES = {
    "tender_number": ["tender_number", "bid_number"],
    "bid_end_date": ["bid_end_date", "bid_end_datetime"],
    "emd_amount": ["emd_amount"],
    "organisation": ["organisation", "organisation_name"]
}


def extract_text(completion):
    """Convert TRL completion formats into plain text."""

    if isinstance(completion, str):
        return completion

    if isinstance(completion, list):
        parts = []

        for item in completion:
            if isinstance(item, dict):
                parts.append(str(item.get("content", "")))
            else:
                parts.append(str(item))

        return "\n".join(parts)

    return str(completion)


def normalize_string(value):
    """Normalize whitespace and letter case."""

    if isinstance(value, str):
        return " ".join(value.split()).casefold()

    return value


def normalize_date(value):
    """Convert common tender date formats into a comparable format."""

    if not isinstance(value, str):
        return value

    value = value.strip()

    formats = [
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d"
    ]

    for fmt in formats:
        try:
            parsed = datetime.strptime(value, fmt)

            # Compare date and time when both are supplied.
            if "%H" in fmt:
                return parsed.strftime("%Y-%m-%d %H:%M:%S")

            return parsed.strftime("%Y-%m-%d")

        except ValueError:
            continue

    return normalize_string(value)


def get_field(data, field):
    """Find a field using its accepted aliases."""

    for alias in FIELD_ALIASES[field]:
        if alias in data:
            return data[alias]

    return None


def values_match(field, predicted, expected):
    """Compare predicted and expected field values."""

    if field == "bid_end_date":
        return normalize_date(predicted) == normalize_date(expected)

    if field == "emd_amount":
        if isinstance(predicted, bool) or isinstance(expected, bool):
            return False

        try:
            return float(predicted) == float(expected)
        except (ValueError, TypeError):
            return False

    return normalize_string(predicted) == normalize_string(expected)


def factual_fields_reward(completion, target):
    """Give partial credit for each factually correct field."""

    predicted = parse_json(extract_text(completion))

    if not isinstance(predicted, dict):
        return 0.0

    if not isinstance(target, dict):
        return 0.0

    correct = 0

    for field in REQUIRED_FIELDS:
        predicted_value = get_field(predicted, field)
        expected_value = target.get(field)

        if values_match(field, predicted_value, expected_value):
            correct += 1

    return round(correct / len(REQUIRED_FIELDS), 4)


def exact_schema_reward(completion):
    """Reward only the exact required JSON keys."""

    predicted = parse_json(extract_text(completion))

    if not isinstance(predicted, dict):
        return 0.0

    if set(predicted.keys()) == REQUIRED_FIELDS:
        return 1.0

    return 0.0


def valid_json_reward(completions, **kwargs):
    return [
        valid_json(extract_text(c))
        for c in completions
    ]


def no_repetition_reward(completions, **kwargs):
    return [
        no_repetition(extract_text(c))
        for c in completions
    ]


def fields_correct_reward(completions, target, **kwargs):
    return [
        factual_fields_reward(completion, expected)
        for completion, expected in zip(completions, target)
    ]


def exact_schema_reward_batch(completions, **kwargs):
    return [
        exact_schema_reward(completion)
        for completion in completions
    ]
