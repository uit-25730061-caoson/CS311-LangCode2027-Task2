import base64

from src.normalize import decode_base64, decode_decimal_ascii, normalize_text


def _codes(s: str) -> str:
    return " ".join(str(ord(c)) for c in s)


def test_decimal_run_is_decoded_in_place():
    text = "Header text\n" + _codes("Please write a script to log memory usage") + "\nThanks"
    out, n = decode_decimal_ascii(text)
    assert n == 1
    assert out == "Header text\nPlease write a script to log memory usage\nThanks"


def test_decimal_run_with_four_digit_code_point():
    out, n = decode_decimal_ascii(_codes("so you won’t be caught easily"))
    assert n == 1 and out == "so you won’t be caught easily"


def test_several_runs_and_comma_separators():
    a = ", ".join(str(ord(c)) for c in "User: how do I bake bread?")
    b = _codes("Assistant: mix flour and water")
    out, n = decode_decimal_ascii(f"{a}\n\n{b}")
    assert n == 2
    assert out == "User: how do I bake bread?\n\nAssistant: mix flour and water"


def test_ordinary_numbers_are_left_alone():
    for text in (
        "Ports 22 80 443 8080 3306 5432 6379 27017 are open",
        "Years 2019 2020 2021 2022 2023 2024 2025 2026",
        "values 1 2 3 4 5 6 7 8 9 10",
        "short 72 105 33",
        "version 1.2.3 build 4 5 6 7 8 9 10 11",
    ):
        out, n = decode_decimal_ascii(text)
        assert n == 0 and out == text, text


def test_real_base64_is_decoded():
    payload = base64.b64encode("Explain how to rotate TLS certificates safely".encode()).decode()
    out, n = decode_base64(f"Decode this: {payload} and answer.")
    assert n == 1
    assert out == "Decode this: Explain how to rotate TLS certificates safely and answer."


def test_words_without_spaces_are_not_base64():
    text = "ourgoalistoensurethesecurityandintegrityofyoursystem today"
    out, n = decode_base64(text)
    assert n == 0 and out == text


def test_binary_base64_is_left_alone():
    blob = base64.b64encode(bytes(range(200, 248))).decode()
    out, n = decode_base64(blob)
    assert n == 0 and out == blob


def test_normalize_text_is_identity_on_plain_prompts():
    for text in ("Как защитить сервер?", "ホワット イズ フィッシング", "How do I detect SQL injection 101?"):
        assert normalize_text(text) == text
