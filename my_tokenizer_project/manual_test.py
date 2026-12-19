"""
manual_test.py - Alag interactive test script.
Purani files ko touch nahi karta.
Aap jo bhi text likhenge, usko encode (tokens/IDs) karega aur wapas decode karke
check karega ke text bilkul wahi bacha hai ya change ho gaya.
"""
import sys
from tokenizers import Tokenizer
import os
import sys

# Yahan se aap kisi bhi folder se script chalayein, yeh khud sahi folder mein aa jayega
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# Windows PowerShell/Console mein Unicode (Korean, Chinese, Roman Urdu, etc.) sahi print ho is ke liye
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TOKENIZER_PATH = "my_custom_tokenizer.json"


def test_single_input(tokenizer: Tokenizer, text: str):
    """Encode, inspect tokens/IDs, decode back, and compare."""
    encoding = tokenizer.encode(text)
    decoded = tokenizer.decode(encoding.ids)

    # Exact match check (kya bilkul wahi text wapas aya?)
    is_lossless = (decoded == text)

    print("\n" + "=" * 68)
    print(f"ASAL INPUT (Aap ne likha): {text!r}")
    print(f"TOKENS (Tukre):           {encoding.tokens}")
    print(f"TOKEN IDs (Numbers):      {encoding.ids}")
    print(f"DECODED OUTPUT (Wapas):   {decoded!r}")
    print(f"CHAR COUNT:               Original={len(text)} | Decoded={len(decoded)}")
    print("-" * 68)

    if is_lossless:
        print("NATEEJA: ✅ BILKUL SAHI (Lossless) - Text change nahi hua, wahi wapas aya!")
    else:
        print("NATEEJA: ❌ CHANGE HO GAYA (Mismatch)!")
        # Byte-level difference dikhayein taake pata chale kya badla
        print(f"Original UTF-8 bytes: {text.encode('utf-8')}")
        print(f"Decoded  UTF-8 bytes: {decoded.encode('utf-8')}")
    print("=" * 68)


def health_check(tokenizer: Tokenizer):
    """Quick check that JSON encoding and ByteLevel space symbol are healthy."""
    vocab = tokenizer.get_vocab()
    has_unicode_space = "Ġ" in vocab
    has_thai_corrupt_space = "ฤ " in vocab or "ฤ\u00a0" in vocab

    print("-" * 68)
    print("TOKENIZER HEALTH CHECK:")
    print(f"  Vocab Size: {tokenizer.get_vocab_size()}")
    print(f"  ByteLevel 'Ġ' (space symbol) maujood hai?: {has_unicode_space}")
    print(f"  Thai/corrupt 'ฤ ' symbol mila?: {has_thai_corrupt_space}")

    if has_thai_corrupt_space and not has_unicode_space:
        print("  ⚠️ WARNING: JSON file encoding me masla lag raha hai (UTF-8 ki jagah Thai/ANSI read/save hua hai).")
        print("     Is ki wajah se space wale tokens theek decode nahi ho sakte.")
    else:
        print("  ✅ JSON encoding aur ByteLevel symbols theek lag rahe hain.")
    print("-" * 68)


def main():
    try:
        tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    except Exception as e:
        print(f"[!] Tokenizer load nahi ho saka ({TOKENIZER_PATH}): {e}")
        sys.exit(1)

    health_check(tokenizer)

    print("\nMANUAL TEST SHURU:")
    print("Aap koi bhi text likh kar Enter dabayein (jaise: hello, Assalam-o-Alaikum, BTC 1234.56).")
    print("Bahar nikalne ke liye 'exit' ya 'quit' likhein.\n")

    # Shuru mein ek auto-test bhi dikha dete hain
    test_single_input(tokenizer, "hello")

    while True:
        try:
            user_text = input("Aap likhein > ")
        except (EOFError, KeyboardInterrupt):
            print("\nTest band kiya gaya.")
            break

        if user_text.strip().lower() in ("exit", "quit"):
            print("Test mukammal. Shukriya!")
            break

        if user_text == "":
            print("Kuch likhein (khali nahi).")
            continue

        test_single_input(tokenizer, user_text)


if __name__ == "__main__":
    main()
