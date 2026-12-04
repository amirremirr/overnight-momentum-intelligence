"""SMTP email delivery (e.g. Gmail with an app password). Optional backup channel."""
from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

from ..config import Secrets


def send_email(secrets: Secrets, subject: str, html_body: str, attachment: Path | None = None) -> None:
    if not (secrets.smtp_host and secrets.smtp_user and secrets.smtp_password and secrets.email_to):
        raise RuntimeError("SMTP_HOST, SMTP_USER, SMTP_PASSWORD and EMAIL_TO must be set for email")
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = secrets.email_from or secrets.smtp_user
    msg["To"] = secrets.email_to
    body = html_body.replace("\n", "<br>\n")
    msg.set_content("This report is HTML. Open it in an HTML-capable mail client.")
    msg.add_alternative(f"<html><body style='font-family:Arial,sans-serif;font-size:14px'>{body}</body></html>", subtype="html")
    if attachment and attachment.exists():
        msg.add_attachment(
            attachment.read_bytes(),
            maintype="application",
            subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=attachment.name,
        )
    ctx = ssl.create_default_context()
    if secrets.smtp_port == 465:
        with smtplib.SMTP_SSL(secrets.smtp_host, secrets.smtp_port, context=ctx, timeout=30) as s:
            s.login(secrets.smtp_user, secrets.smtp_password)
            s.send_message(msg)
    else:
        with smtplib.SMTP(secrets.smtp_host, secrets.smtp_port, timeout=30) as s:
            s.starttls(context=ctx)
            s.login(secrets.smtp_user, secrets.smtp_password)
            s.send_message(msg)
