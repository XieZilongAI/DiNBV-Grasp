def override(candidate, rules, category):
    return bool(candidate and candidate["branch"] == "specialist" and category in rules["allow"])
