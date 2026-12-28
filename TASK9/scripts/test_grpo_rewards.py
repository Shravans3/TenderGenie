
from grpo_reward_functions import (
    factual_fields_reward,
    exact_schema_reward,
    valid_json_reward,
    no_repetition_reward
)

target = {
    "tender_number": "GEM/2026/B/8245993",
    "bid_end_date": "04-12-2026 13:00:00",
    "emd_amount": 49500,
    "organisation": "Office Of Dg (ace)"
}

# Test 1: Perfect answer
correct = """{
    "tender_number": "GEM/2026/B/8245993",
    "bid_end_date": "04-12-2026 13:00:00",
    "emd_amount": 49500,
    "organisation": "Office Of Dg (ace)"
}"""

# Test 2: Correct facts, alternative key names and date format
alternative = """{
    "bid_number": "GEM/2026/B/8245993",
    "bid_end_date": "2026-12-04 13:00:00",
    "emd_amount": 49500,
    "organisation_name": "Office of DG (ACE)"
}"""

# Test 3: Only two fields correct
partial = """{
    "tender_number": "GEM/2026/B/8245993",
    "bid_end_date": "2026-12-05 13:00:00",
    "emd_amount": 10000,
    "organisation": "Office Of Dg (ace)"
}"""

# Test 4: Invalid JSON
invalid = """{
    "tender_number": "GEM/2026/B/8245993",
    "emd_amount": 49500,
}"""

tests = [
    ("Perfect answer", correct),
    ("Alternative keys and date", alternative),
    ("Partially correct", partial),
    ("Invalid JSON", invalid)
]

for name, completion in tests:
    print("\n" + "=" * 45)
    print(name)

    print("Valid JSON:",
          valid_json_reward([completion]))

    print("Factual reward:",
          factual_fields_reward(completion, target))

    print("Exact schema reward:",
          exact_schema_reward(completion))

    print("Repetition reward:",
          no_repetition_reward([completion]))
