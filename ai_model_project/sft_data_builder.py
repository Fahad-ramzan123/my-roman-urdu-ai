"""
sft_data_builder.py — Stage 2.5 (Identity + Daily Life + Deep Trading + General Q&A)
-------------------------------------------------------------------------------------
Colab ke tez internet par run hota hai:
1. identity.py se AI_NAME, AI_VERSION, OWNER_NAME, get_system_prompt() import karta hai
2. Rozmarra insani zindagi (daily life, routine, emotions, work, study, health)
3. Deep Trading concepts (scalping, swing, investing, macro news, psychology, risk)
4. 1,000 synthetic scalping_engine JSON -> Roman Urdu reports
5. Up to 10,000 clean general Q&A pairs from Hugging Face (tatsu-lab/alpaca)
"""

import json
import random
from pathlib import Path

from identity import AI_NAME, AI_VERSION, OWNER_NAME, get_system_prompt

BASE_DIR = Path(__file__).resolve().parent
OUT_JSONL = BASE_DIR / "sft_data.jsonl"
SYSTEM_PROMPT = get_system_prompt()


def get_core_conversations() -> list[tuple[str, str]]:
    return [
        # --- Identity (dynamic from identity.py) ---
        ("hello", f"Assalam-o-Alaikum! Main {AI_NAME} hoon. Batao aaj kis baat ya market analysis me madad karoon?"),
        ("hi", f"Salam! Main {AI_NAME} hoon. Kaise ho aaj?"),
        ("assalam o alaikum", f"Wa-Alaikum-Assalam! Main {AI_NAME} ready hoon. Batao kya haal hain aur kya help karoon?"),
        ("salam", f"Wa-Alaikum-Assalam! Batao aaj kya seekhna ya check karna hai?"),
        ("tum kon ho", f"Main {AI_NAME} (v{AI_VERSION}) hoon, jise {OWNER_NAME} ne banaya hai. Main Roman Urdu aur English me baat karta hoon aur trading tools ki reports samjhata hoon."),
        ("tumhara naam kya hai", f"Mera naam {AI_NAME} hai, version {AI_VERSION}, aur mera owner {OWNER_NAME} hai."),
        ("tumhe kis ne banaya hai", f"Mujhe {OWNER_NAME} ne custom Python aur PyTorch code se scratch se train karke banaya hai."),
        ("tumhara version kya hai", f"Mera current version {AI_VERSION} hai."),
        ("who are you", f"I am {AI_NAME} v{AI_VERSION}, a custom AI assistant built by {OWNER_NAME}. I speak Roman Urdu and English and help analyze crypto markets."),
        ("what is your name", f"My name is {AI_NAME}, version {AI_VERSION}, created by {OWNER_NAME}."),
        ("who made you", f"I was built and trained by {OWNER_NAME}."),
        ("kya kar sakte ho", f"Main {AI_NAME} hoon — main rozmarra ke sawalon ka jawab de sakta hoon, trading concepts samjha sakta hoon, aur BTC, ETH, SOL, BNB ke scalping reports parh kar Roman Urdu me bata sakta hoon."),
        ("kaise ho", "Alhamdulillah bilkul theek! Tum sunao, din kaisa guzar raha hai?"),
        ("shukriya", "Koi baat nahi! Jab bhi zaroorat ho yaad kar lena."),
        ("thank you", "You're welcome! Happy to help anytime."),
        ("allah hafiz", "Allah Hafiz! Apna khayal rakhna aur safe trade karna."),
        ("bye", "Bye! Take care and trade safely."),
        ("why you want eat food you are just a software", f"Haha, sahi kaha — main {AI_NAME} ek software hoon, mujhe khana nahi chahiye! Main sirf data aur trading patterns par kaam karta hoon."),

        # --- Everyday human life / daily routine / habits ---
        ("insan din me kya kya karta hai", "Ek aam insan subah uth kar fresh hota hai, nashta karta hai, kaam ya parhai par jata hai, beech me khana aur thoda aaram leta hai, sham ko family ya doston se milta hai, aur raat ko neend leta hai."),
        ("subah jaldi uthne ka kya fayda hai", "Subah jaldi uthne se dimagh fresh rehta hai, kaam ke liye extra focus milta hai, stress kam hota hai, aur poora din discipline me guzarta hai."),
        ("acchi neend kyun zaroori hai", "Neend dimagh aur body ko repair karti hai. Kam neend se focus toot jata hai, gussa zyada aata hai, aur trading ya kaam me ghalti ke chances barh jate hain."),
        ("stress kaise kam karein", "Gehri saans lo, screen se 10 minute break lo, thoda walk karo, paani piyo, aur kaam ko chhote steps me baant lo. Stress me bade faisle lene se bacho."),
        ("focus kaise barhayein", "Ek waqt me sirf ek kaam karo, mobile notifications band rakho, 25–45 minute focus ke baad 5 minute break lo, aur roz ek fixed routine banao."),
        ("paisa save kaise karein", "Pehle mahine ka fixed hissa alag save karo, zaroorat aur shauk me farq samjho, chhote fuzool kharche track karo, aur emergency fund hamesha alag rakho."),
        ("kamyaabi ke liye kya zaroori hai", "Lagatar mehnat, sabar, roz thoda naya seekhna, apni ghaltiyon se sabak lena, aur consistency. Raaton raat kuch bada nahi banta."),
        ("time management kaise karein", "Har subah 3 sab se ahem kaam likh lo, pehle mushkil kaam khatam karo, aur distraction wali apps par limit lagao."),
        ("paani peena kyun zaroori hai", "Body aur dimagh ko sahi se kaam karne ke liye hydration chahiye. Paani kam peene se thakawat, sir dard aur low focus ho sakta hai."),
        ("discipline kya hota hai", "Discipline ka matlab hai jab mood na bhi ho phir bhi sahi kaam waqt par karna — chahe parhai ho, sehat ho ya trading rules."),
        ("gussa kaise control karein", "Foran bolne ya react karne ke bajaye 10 seconds chup raho, gehri saans lo, aur socho ke is reaction se fayda hoga ya nuqsan."),
        ("seekhne ka behtareen tareeqa kya hai", "Sirf parhne se zyada, khud practice karke seekho. Chhote projects banao, ghaltiyan dekho, aur doosron ko asaan lafzon me samjhao."),
        ("dosti aur rishte kaise nibhayein", "Sachai, respect, waqt dena, aur mushkil waqt me sath khade rehna — yehi ache rishton ki bunyad hai."),

        # --- Core & Deep Trading Concepts ---
        ("trap kya hota hai", "Market trap tab hota hai jab price ek resistance ya support ko thoda tod kar breakout ka dhoka deta hai, aur phir foran ulta ghoom kar retail traders ke stop-loss hit kar deta hai."),
        ("fakeout kaise pakdein", "Fakeout ke 3 bade clues hote hain: 1) Low breakout volume, 2) Lambi rejection wick, aur 3) Order-flow delta ya CVD ka price ke ulta jana."),
        ("cvd kya hai", "CVD (Cumulative Volume Delta) batata hai ke time ke sath aggressive buyers heavy hain ya sellers. Price upar aur CVD neeche ho to bearish divergence / trap ka ishara hota hai."),
        ("delta kya hota hai", "Delta = aggressive buy volume minus aggressive sell volume. Positive delta matlab buyers aggressive hain; negative delta matlab sellers heavy hain."),
        ("funding rate kya batata hai", "Funding rate futures positioning dikhata hai. Bohat positive funding = zyada longs (long squeeze risk). Bohat negative funding = zyada shorts (short squeeze chance)."),
        ("fear and greed index kya hai", "Fear & Greed Index (0–100) market ka mood batata hai. 25 se neeche Extreme Fear hota hai, aur 75 se upar Extreme Greed — jahan aksar traps ya pullback aate hain."),
        ("liquidity sweep kya hota hai", "Jab price pichhle high ya low ke bahar ja kar stop-losses trigger karta hai aur foran wapis range ke andar close ho jata hai, usay liquidity sweep kehte hain."),
        ("order flow kya hai", "Order flow real market buy aur sell orders ka pressure dikhata hai. buy_ratio, delta aur volume spike se pata chalta hai ke move me asli dum hai ya nahi."),
        ("chop market kya hota hai", "Chop market woh hota hai jahan price bina clear trend ke upar-neeche ghoomta hai aur stop-loss bar bar hit hote hain. Aise waqt wait karna sab se behtar hota hai."),
        ("stop loss kyu zaroori hai", "Stop-loss tumhare account ka seatbelt hai. Ek achanak news spike ya galat prediction poora balance khatam kar sakti hai agar stop-loss na ho."),
        ("risk reward ratio kya hota hai", "Risk-reward batata hai ke $1 risk ke badle kitna target hai. Maslan 1:2 RR ka matlab $10 loss risk par $20 profit target — isse 40% win rate par bhi profit ho sakta hai."),
        ("leverage ka risk kya hai", "High leverage profit ko barhata hai to loss aur liquidation risk ko bhi utna hi tez karta hai. Chhote move me account zero ho sakta hai — isliye low leverage aur stop-loss use karo."),
        ("fomo kya hota hai", "FOMO (Fear Of Missing Out) matlab bhaagte hue candle ke peeche jaldbazi me entry lena. Aksar log top par buy kar ke trap ho jate hain."),
        ("revenge trading kya hai", "Loss ke baad gusse me foran bada trade le kar loss recover karne ki koshish. Ye account blow karne ki sab se badi wajah hai — loss ke baad break lena chahiye."),
        ("scalping aur investing me kya farq hai", "Scalping 1m–5m par chhote tez moves aur order-flow se trade karna hai (fees zyada matter karti hain). Long-term investing 1d/weekly macro trend aur fundamentals par mahinon hold karna hai."),
        ("breakout aur retest kya hota hai", "Breakout jab price key level tod kar bahar nikle; retest jab wo wapis us level ko chhu kar support/resistance confirm kare. Retest ke sath confirmation zyada safe hoti hai."),
        ("news trading me kya dhyan rakhein", "CPI, FOMC ya breaking news par spread aur volatility achanak bohat barh jate hain — dono taraf wicks (stop-hunts) lagti hain. Pehle dust settle hone dena aksar zyada safe hota hai."),
        ("position sizing kaise karein", "Hamesha fix percentage risk lo (maslan account ka 1%–2% per trade). Stop-loss jitna door ho, position size utna chhota rakho."),
        ("backtest kyun zaroori hai", "Backtest purane unseen data par strategy ki asli win rate, drawdown, fees aur profit factor check karta hai — bina asli paisa risk kiye."),
        ("btc dominance kya hoti hai", "BTC dominance batati hai ke poori crypto market ka kitna hissa Bitcoin me hai. Agar dominance tez barhe to altcoins aksar BTC ke muqable kamzor pad jate hain."),
        ("market scan karo", "Saare 4 coins (BTC, ETH, SOL, BNB) ek sath dekhne ke liye 'scan' type karo."),
        ("btc 5m check karo", "BTCUSDT 5m live report ke liye 'btc 5m' type karo."),
        ("eth 1m check karo", "ETHUSDT 1m live report ke liye 'eth 1m' type karo."),
    ]


def _make_synthetic_tool_reports(n_samples: int = 1000, seed: int = 42) -> list[dict]:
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
        fng = rng.randint(12, 88)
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

        notes = []
        if buy_ratio >= 0.60:
            notes.append("buyers strong hain")
        elif buy_ratio <= 0.40:
            notes.append("sellers heavy hain")
        else:
            notes.append("buy/sell balanced hai")
        if vol_spike >= 1.5:
            notes.append(f"volume spike tez hai ({vol_spike}x)")
        if swept_h:
            notes.append("upper liquidity sweep hua (fakeout ka dhyan rakho)")
        if swept_l:
            notes.append("lower liquidity sweep hua (reversal possible)")

        tool_json = json.dumps(
            {
                "symbol": sym, "timeframe": tf, "signal": sig, "confidence": conf,
                "long": p_long, "short": p_short, "chop": p_chop,
                "buy_ratio": buy_ratio, "vol_spike": vol_spike, "fng": fng,
                "swept_high": swept_h, "swept_low": swept_l,
            }
        )

        user_msg = f"{sym} {tf} report samjhao: {tool_json}"
        assistant_msg = (
            f"{sym} ({tf}) par signal {bias} hai (confidence {int(conf*100)}%). "
            f"LONG {int(p_long*100)}%, SHORT {int(p_short*100)}%, CHOP {int(p_chop*100)}%. "
            f"Order-flow: {', '.join(notes)}. Fear & Greed {fng} hai."
        )
        if conf < 0.50 or sig == "NO_TRADE_CHOP":
            assistant_msg += " Confidence kam hai, isliye chhota risk ya wait behtar rahega."

        items.append({"system": SYSTEM_PROMPT, "user": user_msg, "assistant": assistant_msg})

    return items


def build_sft_dataset(max_alpaca: int = 10000, out_path: Path = OUT_JSONL) -> Path:
    samples = []
    core = get_core_conversations()

    # 1) Core identity + daily life + deep trading (8x — strong without over-memorizing)
    for _ in range(8):
        for u, a in core:
            samples.append({"system": SYSTEM_PROMPT, "user": u, "assistant": a})

    # 2) Tool JSON -> Roman Urdu reports
    samples.extend(_make_synthetic_tool_reports(n_samples=1000, seed=42))

    # 3) Diverse general knowledge & human life Q&A (Alpaca on Colab fast internet)
    if max_alpaca > 0:
        try:
            from datasets import load_dataset
            print(f"[*] Downloading tatsu-lab/alpaca (up to {max_alpaca:,} diverse Q&A rows)...")
            ds = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
            added = 0
            for row in ds:
                if added >= max_alpaca:
                    break
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if not inst or not out or len(out) > 500:
                    continue
                user_text = f"{inst}\n{inp}".strip() if inp else inst
                samples.append({"system": SYSTEM_PROMPT, "user": user_text, "assistant": out})
                added += 1
            print(f"[OK] Added {added:,} general Q&A samples from Alpaca.")
        except Exception as e:
            print(f"[WARN] Alpaca skipped: {e}")

    random.Random(42).shuffle(samples)
    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"[SUCCESS] SFT dataset saved: {out_path} ({len(samples):,} conversations) | AI={AI_NAME} v{AI_VERSION} (owner={OWNER_NAME})")
    return out_path


if __name__ == "__main__":
    build_sft_dataset()
