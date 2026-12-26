import requests


def send_signal(token, chat_id, symbol, signal):
    """Send text only; no trading or order placement endpoints are used."""
    direction = "خرید" if signal["direction"] == "BUY" else "فروش"
    targets = signal["targets"]
    text = (
        f"🚨 SMART RADAR | سیگنال آزمایشی\n"
        f"نماد: {symbol}\nجهت: {direction}\n"
        f"تایم‌فریم: 5 دقیقه\n"
        f"ورود مرجع: {signal['entry']}\nحد ضرر: {signal['stop']}\n"
        f"TP1: {targets[0]}\nTP2: {targets[1]}\nTP3: {targets[2]}\n"
        f"امتیاز قوانین: {signal['score']}/9\n"
        f"زمان کندل: {signal['signal_time']}\n"
        f"استراتژی: {signal['strategy']}\n"
        f"این پیام توصیه مالی یا اجرای معامله نیست."
    )
    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": text},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram API error: {payload}")
