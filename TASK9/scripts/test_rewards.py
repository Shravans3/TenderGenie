
from reward_functions import (
    valid_json,
    no_repetition,
    fields_correct
)


good_json = """
{
    "tender_number": "GEM/2026/B/1234567",
    "bid_end_date": "2026-12-30 15:00",
    "emd_amount": 50000,
    "organisation": "Indian Army"
}
"""

bad_json = '{"tender_number": '

# Test 1: valid_json
valid_json_tests = [
    (good_json, 1.0),
    ('{"a": 1}', 1.0),
    ('{"x": "hello"}', 1.0),
    (bad_json, 0.0),
    ('This is not JSON', 0.0),
    ('{"a": 1, "a": 2}', 0.0),
]

# Test 2: no_repetition
repetition_tests = [
    ("Tender number GEM123", 1.0),
    ("Indian Army tender", 1.0),
    ("Hello world", 1.0),
    ("test test test test", 0.0),
    ("hello\nhello\nhello", 0.0),
    ("tender tender tender tender", 0.0),
]

# Test 3: fields_correct
fields_tests = [
    (good_json, 1.0),

    ('{"tender_number":"GEM123",'
     '"bid_end_date":"2026-12-30",'
     '"emd_amount":1000,'
     '"organisation":"Army"}', 1.0),

    ('{"tender_number":"GEM123",'
     '"bid_end_date":null,'
     '"emd_amount":null,'
     '"organisation":"Army"}', 1.0),

    ('{"tender_number":"GEM123",'
     '"emd_amount":1000,'
     '"organisation":"Army"}', 0.75),

    ('{"tender_number":123,'
     '"bid_end_date":"2026-12-30",'
     '"emd_amount":1000,'
     '"organisation":"Army"}', 0.75),

    (bad_json, 0.0),

    # Reward-hacking attempt: duplicate field
    ('{"tender_number":"GEM123",'
     '"tender_number":"GEM999",'
     '"bid_end_date":"2026-12-30",'
     '"emd_amount":1000,'
     '"organisation":"Army"}', 0.0),
]


def run_tests(name, function, tests):
    print(f"\nTesting {name}")
    print("-" * 45)

    passed = 0

    for index, (completion, expected) in enumerate(tests, 1):
        actual = function(completion)

        success = abs(actual - expected) < 0.0001

        if success:
            passed += 1

        print(
            f"Test {index}: "
            f"Expected={expected}, "
            f"Actual={actual}, "
            f"{'PASS' if success else 'FAIL'}"
        )

    print(f"Result: {passed}/{len(tests)} passed")

    assert passed == len(tests), f"{name} tests failed!"


if __name__ == "__main__":

    run_tests(
        "valid_json",
        valid_json,
        valid_json_tests
    )

    run_tests(
        "no_repetition",
        no_repetition,
        repetition_tests
    )

    run_tests(
        "fields_correct",
        fields_correct,
        fields_tests
    )

    print("\nAll reward tests completed!")

    from reward_functions import fields_correct_against_expected

expected = """
{
    "tender_number": "GEM123",
    "bid_end_date": "2026-12-30",
    "emd_amount": 50000,
    "organisation": "Indian Army"
}
"""

print("\nGround Truth Accuracy Tests")

print(fields_correct_against_expected(good_json, expected))
# Expected: 1.0

wrong_emd = """
{
    "tender_number": "GEM123",
    "bid_end_date": "2026-12-30",
    "emd_amount": 5000,
    "organisation": "Indian Army"
}
"""

print(fields_correct_against_expected(wrong_emd, expected))
# Expected: 0.75