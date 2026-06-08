#!/usr/bin/env python3
"""
Wispr Flow Mixer -- photo emailer.

Builds one personalised email per attendee:
  - their hero shot (if matched), shown first
  - the 4 shared "best of the night" photos
All photos are resized and embedded INLINE, so the image bytes live inside the
email. Once sent, you can delete the local photos and nothing breaks.

Inputs:
  general/         the 4 (or so) shared photos, same for everyone
  candids/         source folder for the hero photos (full-res, fine to delete after)
  names.csv        email,name  -- your final emailable list (everyone who gets a mail)
  hero_matches.csv email,hero_photo,...  -- from hero_matcher.py (who gets a hero shot)

Install:  pip install Pillow

HOW TO RUN
  1. Fill in SENDER_EMAIL + APP_PASSWORD (a Google App Password; needs 2FA on the
     account. If your Workspace admin blocks app passwords, tell me and I'll switch
     this to the Gmail API instead.)
  2. Leave MODE = "test" and set TEST_REDIRECT to your own address. Run it.
     Every email lands in YOUR inbox, personalised per person, so you can eyeball it.
  3. Happy with how it looks? Set MODE = "send" and run again. Real send.
  4. Then delete candids/ and matched/ -- the photos are already inside the emails.
"""

import os
import io
import csv
import ssl
import time
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

from PIL import Image, ImageOps

# ---------- CONFIG ----------
SMTP_HOST     = "smtp.gmail.com"
SMTP_PORT     = 465
SENDER_EMAIL  = "community@growthx.club"     # the account you're sending from
APP_PASSWORD  = "xxxx xxxx xxxx xxxx"        # Google App Password (not your login password)
SENDER_NAME   = "GrowthX Community"
SUBJECT       = "you, at the wispr flow mixer"

GENERAL_DIR   = "general"
CANDIDS_DIR   = "candids"
NAMES_CSV     = "names.csv"
MATCHED_CSV   = "hero_matches.csv"

MODE          = "test"           # "test" -> all mail goes to TEST_REDIRECT;  "send" -> real send
TEST_REDIRECT = "you@example.com"
LIMIT         = 0                # 0 = everyone; set e.g. 3 to only process the first 3
MAX_DIM       = 1600             # longest photo edge in px after resize
JPEG_QUALITY  = 80
SLEEP_SECONDS = 0.4              # gentle gap between sends
# ----------------------------

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def resized_jpeg_bytes(path):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)          # respect phone-camera rotation
    im = im.convert("RGB")
    im.thumbnail((MAX_DIM, MAX_DIM))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return buf.getvalue()


def load_names(path):
    out = {}
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and "@" in row[0]:
                out[row[0].strip().lower()] = row[1].strip()
    return out


def load_heroes(path):
    out = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                e = (row.get("email") or "").strip().lower()
                hp = (row.get("hero_photo") or "").strip()
                if e and hp:
                    out[e] = hp
    return out


def general_photo_paths():
    return [os.path.join(GENERAL_DIR, f) for f in sorted(os.listdir(GENERAL_DIR))
            if f.lower().endswith(IMG_EXT)]


def build_message(to_email, name, hero_path, general_paths):
    msg = MIMEMultipart("related")
    msg["From"] = f"{SENDER_NAME} <{SENDER_EMAIL}>"
    msg["To"] = to_email
    msg["Subject"] = SUBJECT
    alt = MIMEMultipart("alternative")
    msg.attach(alt)

    first = name.split()[0] if name else "there"
    images = []          # (cid, jpeg_bytes)
    body = ""

    if hero_path and os.path.exists(hero_path):
        images.append(("hero", resized_jpeg_bytes(hero_path)))
        body += (f"<p>hey {first}, thanks for being part of the wispr flow mixer. "
                 f"found a good one of you from the night.</p>")
        body += '<img src="cid:hero" style="width:100%;max-width:560px;border-radius:8px;margin:8px 0;">'
        body += "<p>and a few more from the room:</p>"
    else:
        body += (f"<p>hey {first}, thanks for being part of the wispr flow mixer. "
                 f"a few from the night:</p>")

    for i, gp in enumerate(general_paths):
        cid = f"gen{i}"
        images.append((cid, resized_jpeg_bytes(gp)))
        body += f'<img src="cid:{cid}" style="width:100%;max-width:560px;border-radius:8px;margin:8px 0;">'

    body += "<p>see you at the next one.<br>team growthx</p>"
    html = (f'<div style="font-family:Arial,Helvetica,sans-serif;font-size:15px;'
            f'line-height:1.5;color:#111;max-width:600px;">{body}</div>')
    alt.attach(MIMEText(html, "html"))

    for cid, data in images:
        img = MIMEImage(data, _subtype="jpeg")
        img.add_header("Content-ID", f"<{cid}>")
        img.add_header("Content-Disposition", "inline", filename=f"{cid}.jpg")
        msg.attach(img)
    return msg


def main():
    names = load_names(NAMES_CSV)
    heroes = load_heroes(MATCHED_CSV)
    general = general_photo_paths()
    print(f"recipients: {len(names)} | heroes available: {len(heroes)} | general photos: {len(general)}")
    if not general:
        print("!! no photos found in general/ -- add your shared photos there first.")
        return

    rows = list(names.items())
    if LIMIT:
        rows = rows[:LIMIT]

    if MODE == "test":
        print(f"TEST MODE -- everything goes to {TEST_REDIRECT}\n")
    else:
        print(f"LIVE SEND -- {len(rows)} real recipients\n")

    sent, failed = 0, []
    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ctx) as server:
        server.login(SENDER_EMAIL, APP_PASSWORD)
        for email, name in rows:
            hero = heroes.get(email)
            hero_path = os.path.join(CANDIDS_DIR, hero) if hero else None
            to = TEST_REDIRECT if MODE == "test" else email
            try:
                server.send_message(build_message(to, name, hero_path, general))
                sent += 1
                tag = "hero+general" if hero_path else "general only"
                print(f"  sent -> {to:35s} {name:22s} [{tag}]")
            except Exception as e:
                failed.append((email, str(e)))
                print(f"  FAIL {email}: {e}")
            time.sleep(SLEEP_SECONDS)

    print(f"\ndone. {sent} sent, {len(failed)} failed.")
    if failed:
        with open("send_failures.csv", "w", newline="") as f:
            csv.writer(f).writerows([("email", "error")] + failed)
        print("  failures logged -> send_failures.csv")


if __name__ == "__main__":
    main()
