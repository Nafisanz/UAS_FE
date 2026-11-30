"""Generator data SINTETIS kecil untuk uji coba kode (bukan untuk laporan!)."""
import random
import pandas as pd

random.seed(0)
PHISH = [
    "URGENT: Your account has been suspended! Verify immediately at http://{ip}/login to avoid closure.",
    "Dear customer, unusual activity detected. <a href=\"http://{ip}/v\">www.paypal.com</a> confirm your password now!",
    "Congratulations winner! Claim your prize of ${n} click here http://bit.ly/{w}{n} act now limited time.",
    "Security alert: your bank account is locked. Update your login at http://secure-{w}.example.ru/@verify",
]
SAFE = [
    "Hi team, the meeting about {w} is moved to {n} pm tomorrow. Please review the attached notes.",
    "Thanks for your email. I will send the {w} report by Friday, let me know if you need changes.",
    "Reminder: lunch on Thursday with the {w} group. Cafeteria at noon, see you there.",
    "Here are the minutes from the {w} project call. Next steps are listed below, regards.",
]
WORDS = ["budget", "design", "invoice", "schedule", "sales", "review", "update", "client", "paper", "code"]


def make(n=800):
    rows = []
    for i in range(n):
        phish = i % 2 == 0
        tpl = random.choice(PHISH if phish else SAFE)
        txt = tpl.format(ip=f"192.168.{random.randint(0,255)}.{random.randint(1,254)}",
                         w=random.choice(WORDS), n=random.randint(1, 9999))
        txt += " " + " ".join(random.choices(WORDS, k=random.randint(3, 15))) + f" ref{i}"
        rows.append({"Email Text": txt, "Email Type": "Phishing Email" if phish else "Safe Email"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    make().to_csv("data/raw/dummy_emails.csv", index=False)
    print("Tersimpan: data/raw/dummy_emails.csv")
