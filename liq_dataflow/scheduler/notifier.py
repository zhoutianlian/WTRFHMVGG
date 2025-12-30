import smtplib

from liq_dataflow.scheduler.config import Config, Logger


def send_email_notification(subject, message):
    if Config["notifications"]["email"]["enabled"]:
        smtp_server = Config["notifications"]["email"]["smtp_server"]
        smtp_port = Config["notifications"]["email"]["smtp_port"]
        sender = Config["notifications"]["email"]["sender"]
        receiver = Config["notifications"]["email"]["receiver"]
        username = Config["notifications"]["email"]["username"]
        password = Config["notifications"]["email"]["password"]

        email_message = f"Subject: {subject}\n\n{message}"
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(username, password)
            server.sendmail(sender, receiver, email_message)
