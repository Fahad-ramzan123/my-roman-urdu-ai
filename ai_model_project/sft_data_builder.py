"""
sft_data_builder.py — Stage 2 (Roman Urdu + Trading Chat SFT) Dataset Builder
------------------------------------------------------------------------------
Colab ke tez internet par run hota hai:
1. Open-source chat/instruction pairs (tatsu-lab/alpaca subset for general Q&A fluency)
2. Rich Roman Urdu + Trading + Tool-Report Q&A pairs (greetings, identity,
   trap/fakeout, order-flow, delta, CVD, funding rate, FnG, risk, JSON->Roman Urdu)
3. Tokenizer ke exact special tokens (<|system|>, <|user|>, <|assistant|>, <|endoftext|>)
   use karke JSONL save karta hai -> sft_data.jsonl
"""

import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUT_JSONL = BASE_DIR / "sft_data.jsonl"

SYSTEM_PROMPT = (
    "Tum ek helpful Roman Urdu aur English Trading AI Assistant ho. "
    "Hamesha mukhtasir, saaf aur sachha jawab do. Trading tools ka JSON data "
    "parh kar asaan Roman Urdu me report batao."
)

# Diverse core Roman Urdu + Trading conversations (seed + variations)
CORE_CONVERSATIONS = [
    # Greetings & identity
    ("hello", "Assalam-o-Alaikum! Main tumhara custom Trading AI hoon. Batao aaj kis coin ya market ka analysis chahiye?"),
    ("hi", "Salam! Kaise ho? Crypto scalping (BTC, ETH, SOL, BNB) ya koi sawal ho to pucho."),
    ("assalam o alaikum", "Wa-Alaikum-Assalam! Main ready hoon. Batao kya help karoon?"),
    ("salam", "Wa-Alaikum-Assalam! Kaise madad kar sakta hoon?"),
    ("tum kon ho", "Main tumhara apna custom-trained Trading AI assistant hoon jo Roman Urdu aur English me baat karta hai aur market tools ke reports samjhata hai."),
    ("who are you", "I am your custom-trained Trading AI assistant. I analyze crypto signals using your scalping tools and report back clearly in Roman Urdu or English."),
    ("kya kar sakte ho", "Main scalping_engine se BTC, ETH, SOL aur BNB ke 1m/5m signals, order-flow, funding rate aur trap clues nikal kar tumhe asaan Roman Urdu me report de sakta hoon."),
    ("kaise ho", "Alhamdulillah bilkul theek! Batao aaj kis coin ka setup dekhna hai?"),
    ("shukriya", "Koi baat nahi! Jab bhi analysis chahiye ho bas bata dena."),
    ("thank you", "You're welcome! Let me know anytime you want to scan the market."),
    ("allah hafiz", "Allah Hafiz! Risk management ka khayal rakhna."),
    ("bye", "Bye! Trade safely and check back anytime."),
    ("why you want eat food you are just a software", "Haha, sahi kaha — main sirf software hoon, mujhe khana nahi chahiye! Main sirf data aur trading patterns par kaam karta hoon."),

    # Trading concepts in Roman Urdu
    ("trap kya hota hai", "Market trap tab hota hai jab price ek resistance ya support ko thoda sa tod kar breakout ka dhoka deta hai, aur phir foran ulta ghoom kar retail traders ke stop-loss hit kar deta hai."),
    ("fakeout kaise pakdein", "Fakeout pakadne ke liye 3 cheezein dekhte hain: 1) Low breakout volume, 2) Lambi wick (rejection), aur 3) Order-flow delta price ke ulta hona ya liquidity sweep ke baad candle wapis range me close hona."),
    ("cvd kya hai", "CVD ka matlab Cumulative Volume Delta hai — ye batata hai ke time ke sath aggressive buyers zyada heavy hain ya sellers. Agar price upar jaye lekin CVD neeche gire to bearish divergence (trap) ka ishara hota hai."),
    ("delta kya hota hai", "Delta = aggressive buy volume minus aggressive sell volume. Positive delta matlab buyers dominate kar rahe hain; negative delta matlab sellers zyada hain."),
    ("funding rate kya batata hai", "Funding rate futures market ki positioning dikhata hai. Bohat positive funding ka matlab zyada log long hain (long squeeze ka risk). Bohat negative funding matlab zyada shorts hain (short squeeze ka chance)."),
    ("fear and greed index kya hai", "Fear and Greed Index (0 se 100) market ka mood batata hai. 25 se neeche Extreme Fear hota hai, aur 75 se upar Extreme Greed — jahan aksar traps ya pullback aate hain."),
    ("liquidity sweep kya hota hai", "Jab price pichhle high ya low ke upar/neeche ja kar stop-losses trigger karta hai aur foran wapis range ke andar close ho jata hai, usay liquidity sweep kehte hain."),
    ("scalping me risk management kaise karein", "Scalping me hamesha fees ka hisab rakho, position size chhota rakho, clear stop-loss use karo, aur choppy / NO_TRADE market me over-trading se bacho."),
    ("order flow kya hai", "Order flow real buy aur sell market orders ka balance dikhata hai — buy_ratio, delta aur volume spike se pata chalta hai ke move ke peeche asli dum hai ya nahi."),
    ("long ya short kab lena chahiye", "Jab signal confidence high ho, order-flow (buy_ratio/delta) direction ko support kare, aur trap/sweep ka risk kam ho — warna NO_TRADE rehna behtar hai."),
    ("chop market kya hota hai", "Chop market woh hota hai jahan price bina clear direction ke upar-neeche ghoomta rehta hai aur stop-loss bar bar hit hote hain. Aise waqt wait karna sab se smart hota hai."),
    ("stop loss kyu zaroori hai", "Stop-loss tumhare account ka seatbelt hai. Ek achanak news spike ya galat prediction poora balance khatam kar sakti hai agar stop-loss na ho."),
    ("btc 5m check karo", "BTCUSDT 5m scalping tool run karne ke liye 'btc 5m' type karo — main turant signal, confidence, order-flow aur trap context report kar dunga."),
    ("eth 1m check karo", "ETHUSDT 1m scalping check karne ke liye 'eth 1m' likho — tool live data se signal nikal dega."),
    ("market scan karo", "Saare 4 coins (BTC, ETH, SOL, BNB) ek sath dekhne ke liye 'scan' type karo."),
]


def _make_synthetic_tool_reports(n_samples: int = 300, seed: int = 42) -> list[dict]:
    """Model ko scalping_engine JSON -> natural Roman Urdu report banana sikhata hai."""
    rng = random.Random(seed)
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
    tfs = ["1m", "5m"]
    items = []

    for _ in range(n_samples):
        sym = rng.choice(symbols)
        tf = rng.choice(tfs)
        p_long = round(rng.uniform(0.10, 0.75), 2)
        p_short = round(rng.uniform(0.10, max(0.12, 0.90 - p_long)), 2)
        p_chop = round(max(0.05, 1.0 - p_long - p_short), 2)
        total = p_long + p_short + p_chop
        p_long, p_short, p_chop = round(p_long / total, 2), round(p_short / total, 2), round(p_chop / total, 2)

        buy_ratio = round(rng.uniform(0.20, 0.80), 2)
        vol_spike = round(rng.uniform(0.40, 2.80), 2)
        fng = rng.randint(15, 85)
        swept_h = rng.choice([0, 0, 1])
        swept_l = rng.choice([0, 0, 1])

        if p_long >= p_short and p_long >= p_chop:
            sig, conf = "LONG", p_long
            bias = "bullish (LONG)"
        elif p_short >= p_long and p_short >= p_chop:
            sig, conf = "SHORT", p_short
            bias = "bearish (SHORT)"
        else:
            sig, conf = "NO_TRADE_CHOP", p_chop
            bias = "choppy / side-way (abhi wait karein)"

        note = []
        if buy_ratio >= 0.60:
            note.append("buyers strong hain")
        elif buy_ratio <= 0.40:
            note.append("sellers heavy hain")
        else:
            note.append("buy/sell balanced hai")

        if vol_spike >= 1.5:
            note.append(f"volume spike tez hai ({vol_spike}x)")
        if swept_h:
            note.append("upper liquidity sweep hua (fakeout ka dhyan rakho)")
        if swept_l:
            note.append("lower liquidity sweep hua (reversal possible)")

        tool_json = json.dumps(
            {
                "symbol": sym,
                "timeframe": tf,
                "signal": sig,
                "confidence": conf,
                "long": p_long,
                "short": p_short,
                "chop": p_chop,
                "buy_ratio": buy_ratio,
                "vol_spike": vol_spike,
                "fng": fng,
                "swept_high": swept_h,
                "swept_low": swept_l,
            }
        )

        user_msg = f"{sym} {tf} report samjhao: {tool_json}"
        assistant_msg = (
            f"{sym} ({tf}) par signal {bias} hai (confidence {int(conf*100)}%). "
            f"Probabilities: LONG {int(p_long*100)}%, SHORT {int(p_short*100)}%, CHOP {int(p_chop*100)}%. "
            f"Order-flow ke mutabiq {', '.join(note)}. Fear & Greed {fng} hai."
        )
        if conf < 0.50 or sig == "NO_TRADE_CHOP":
            assistant_msg += " Confidence kam hai, isliye risk kam rakhein ya behtar setup ka wait karein."

        items.append({"system": SYSTEM_PROMPT, "user": user_msg, "assistant": assistant_msg})

    return items


def build_sft_dataset(max_alpaca: int = 2500, out_path: Path = OUT_JSONL) -> Path:
    samples = []

    # 1) Core Roman Urdu & Trading pairs (oversampled 25x taake strong memorization ho)
    for _ in range(25):
        for u, a in CORE_CONVERSATIONS:
            samples.append({"system": SYSTEM_PROMPT, "user": u, "assistant": a})

    # 2) Tool JSON -> Roman Urdu report pairs
    samples.extend(_make_synthetic_tool_reports(n_samples=600, seed=42))

    # 3) Optional general English Q&A fluency from Hugging Face (tatsu-lab/alpaca)
    if max_alpaca > 0:
        try:
            from datasets import load_dataset
            print(f"[*] Downloading tatsu-lab/alpaca (first {max_alpaca} clean Q&A rows)...")
            ds = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
            added = 0
            for row in ds:
                if added >= max_alpaca:
                    break
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if not inst or not out or len(out) > 450:
                    continue
                user_text = f"{inst}\n{inp}".strip() if inp else inst
                samples.append({"system": SYSTEM_PROMPT, "user": user_text, "assistant": out})
                added += 1
            print(f"[OK] Added {added:,} general Q&A samples from Alpaca.")
        except Exception as e:
            print(f"[WARN] Alpaca skipped (continuing with Roman Urdu + Trading data): {e}")

    random.Random(42).shuffle(samples)
    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"[SUCCESS] SFT dataset saved: {out_path} ({len(samples):,} conversations)")
    return out_path


if __name__ == "__main__":
    build_sft_dataset()
