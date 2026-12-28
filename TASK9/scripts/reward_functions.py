
import json
import re

REQUIRED_FIELDS = {
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation"
}


def parse_json(completion: str):
    def reject_duplicate_keys(pairs):
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate key: {key}")
            result[key] = value

        return result

    try:
        return json.loads(
            completion,
            object_pairs_hook=reject_duplicate_keys
        )
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def valid_json(completion: str) -> float:
    data = parse_json(completion)

    return 1.0 if isinstance(data, dict) else 0.0





def no_repetition(completion: str) -> float:
    """
    Penalize repeated words and duplicate lines.
    """

    words = re.findall(r"\b\w+\b", completion.lower())

    if not words:
        return 0.0

    word_ratio = len(set(words)) / len(words)

    lines = [
        line.strip().lower()
        for line in completion.splitlines()
        if line.strip()
    ]

    if not lines:
        return 0.0

    # Reject duplicate lines
    if len(set(lines)) != len(lines):
        return 0.0

    # Reject excessive word repetition
    if word_ratio <= 0.25:
        return 0.0

    return round(word_ratio, 4)




def fields_correct(completion: str) -> float:
    """
    Check required fields and their data types.
    Explicit null is allowed for optional fields.
    Missing fields are penalized.
    """

    data = parse_json(completion)

    if not isinstance(data, dict):
        return 0.0

    checks = {
        "tender_number": (
            isinstance(data.get("tender_number"), str)
            and bool(data.get("tender_number").strip())
        ),

        "bid_end_date": (
            "bid_end_date" in data
            and (
                data["bid_end_date"] is None
                or (
                    isinstance(data["bid_end_date"], str)
                    and bool(data["bid_end_date"].strip())
                )
            )
        ),

        "emd_amount": (
            "emd_amount" in data
            and (
                data["emd_amount"] is None
                or (
                    isinstance(data["emd_amount"], (int, float))
                    and not isinstance(data["emd_amount"], bool)
                    and data["emd_amount"] >= 0
                )
            )
        ),

        "organisation": (
            isinstance(data.get("organisation"), str)
            and bool(data.get("organisation").strip())
        )
    }

    return round(
        sum(checks.values()) / len(REQUIRED_FIELDS), 4
    )


def fields_correct_against_expected(
    completion: str,
    expected_json: str
) -> float:
    """
    Compare generated tender fields with ground truth.
    """

    predicted = parse_json(completion)
    expected = parse_json(expected_json)

    if not isinstance(predicted, dict):
        return 0.0

    if not isinstance(expected, dict):
        return 0.0

    correct = 0

    for field in REQUIRED_FIELDS:

        if field not in predicted or field not in expected:
            continue

        actual_value = predicted[field]
        expected_value = expected[field]

        if isinstance(actual_value, str) and isinstance(expected_value, str):
            match = (
                " ".join(actual_value.split()).casefold()
                ==
                " ".join(expected_value.split()).casefold()
            )

        elif (
            isinstance(actual_value, (int, float))
            and not isinstance(actual_value, bool)
            and isinstance(expected_value, (int, float))
            and not isinstance(expected_value, bool)
        ):
            match = actual_value == expected_value

        else:
            match = actual_value == expected_value

        if match:
            correct += 1

    return round(correct / len(REQUIRED_FIELDS), 4)
