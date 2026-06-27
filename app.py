#!/usr/bin/env python3
"""Amara Live API + Web Chat Server."""

from fastapi import FastAPI, HTTPException, Response, Request, Header
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv, dotenv_values
from datetime import datetime, timezone, timedelta
from contextlib import asynccontextmanager
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import sqlite3
import os
import json
import io
import csv
import time
import secrets
import hmac
import hashlib
import logging
import requests
import smtplib
import re
import html
import subprocess
from urllib.parse import quote_plus, unquote, urlparse, parse_qs
from email.message import EmailMessage

from main_enhanced import EnhancedAIBot

logger = logging.getLogger(__name__)


def load_env_safely() -> None:
  app_env = os.getenv("APP_ENV", os.getenv("ENVIRONMENT", "dev")).lower()
  allow_dotenv_in_prod = os.getenv("ALLOW_DOTENV_IN_PROD", "false").lower() in ("1", "true", "yes")
  if app_env in ("prod", "production") and not allow_dotenv_in_prod:
    logger.info("Production environment detected; skipping .env load and using OS environment variables.")
    return
  load_dotenv(override=False)


load_env_safely()

_dotenv_values = dotenv_values(".env")

APP_NAME = "Amara Live"
DB_PATH = os.getenv("AMARA_MEMORY_DB", "amara_memory.sqlite3")
AI_HUMAN_PROVIDER = os.getenv("AI_HUMAN_PROVIDER", "custom_stream")
AI_HUMAN_STREAM_URL = os.getenv("AI_HUMAN_STREAM_URL", "")
AI_HUMAN_LOOP_URL = os.getenv("AI_HUMAN_LOOP_URL", "")
AI_HUMAN_PERSONA = os.getenv("AI_HUMAN_PERSONA", "Amara")
APP_TIMEZONE = os.getenv("AMARA_TIMEZONE", "America/New_York")
STRIPE_WEBHOOK_SECRET = os.getenv("STRIPE_WEBHOOK_SECRET", "").strip()
PAYMENT_WEBHOOK_STRICT = os.getenv("PAYMENT_WEBHOOK_STRICT", "false").lower() in ("1", "true", "yes")
PAYMENT_WEBHOOK_TOLERANCE_SECONDS = int(os.getenv("PAYMENT_WEBHOOK_TOLERANCE_SECONDS", "300"))
DEFAULT_VOICE_HINT = os.getenv("AMARA_DEFAULT_VOICE_HINT", "").strip()
_fieldpro_min_payment_raw = str(os.getenv("FIELDPRO_MIN_PAYMENT_USD", "")).strip() or str(_dotenv_values.get("FIELDPRO_MIN_PAYMENT_USD", "29")).strip() or "29"
FIELDPRO_MIN_PAYMENT_USD = int(_fieldpro_min_payment_raw)
FIELDPRO_APPROVAL_PIN = (os.getenv("FIELDPRO_APPROVAL_PIN", "").strip() or str(_dotenv_values.get("FIELDPRO_APPROVAL_PIN", "")).strip())
OWNER_ACCESS_PIN = (os.getenv("AMARA_OWNER_PIN", "").strip() or FIELDPRO_APPROVAL_PIN)
OWNER_SESSION_TTL_SECONDS = int(os.getenv("AMARA_OWNER_SESSION_TTL_SECONDS", "43200"))
OWNER_SESSIONS: dict[str, float] = {}
PROMO_VIDEO_PATH_RAW = (
  os.getenv("AMARA_PROMO_VIDEO_PATH", "").strip()
  or str(_dotenv_values.get("AMARA_PROMO_VIDEO_PATH", "")).strip()
)
PROMO_VIDEO_URL_OVERRIDE = (
  os.getenv("AMARA_PROMO_VIDEO_URL", "").strip()
  or str(_dotenv_values.get("AMARA_PROMO_VIDEO_URL", "")).strip()
)
APP_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_promo_video_path() -> str:
  raw = (PROMO_VIDEO_PATH_RAW or "").strip()
  if not raw:
    return ""
  if os.path.isabs(raw):
    return raw
  return os.path.join(APP_ROOT_DIR, raw)


def promo_video_exists() -> bool:
  path = resolve_promo_video_path()
  return bool(path and os.path.isfile(path))


def app_now_iso() -> str:
  try:
    tz = ZoneInfo(APP_TIMEZONE)
  except ZoneInfoNotFoundError:
    # Fallback to EST when IANA tzdata is unavailable on the host.
    tz = timezone(timedelta(hours=-5), name="EST")
  return datetime.now(tz).isoformat()


def provider_status() -> dict:
  provider = os.getenv("LLM_PROVIDER", "ollama").lower()
  openai_key = os.getenv("OPENAI_API_KEY", "").strip()
  openai_configured = bool(openai_key and openai_key != "your_key_here")
  ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
  ollama_reachable = False

  try:
    requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=3)
    ollama_reachable = True
  except Exception:
    ollama_reachable = False

  return {
    "provider": provider,
    "openai_configured": openai_configured,
    "failover_ready": provider == "auto" and openai_configured,
    "ollama_url": ollama_url,
    "ollama_reachable": ollama_reachable,
  }


def cleanup_owner_sessions() -> None:
  now_ts = time.time()
  expired = [token for token, exp in OWNER_SESSIONS.items() if exp <= now_ts]
  for token in expired:
    OWNER_SESSIONS.pop(token, None)


def issue_owner_session() -> tuple[str, int]:
  cleanup_owner_sessions()
  token = secrets.token_urlsafe(32)
  expires_at = time.time() + max(300, OWNER_SESSION_TTL_SECONDS)
  OWNER_SESSIONS[token] = expires_at
  return token, int(expires_at)


def is_valid_owner_session(token: str) -> bool:
  cleanup_owner_sessions()
  if not token:
    return False
  expires_at = OWNER_SESSIONS.get(token)
  if not expires_at:
    return False
  return expires_at > time.time()


def require_owner_session(owner_session_token: str) -> None:
  if not OWNER_ACCESS_PIN:
    raise HTTPException(status_code=503, detail="Owner access is not configured on this server.")
  if not is_valid_owner_session(owner_session_token):
    raise HTTPException(status_code=403, detail="Owner session required.")


def warm_ollama_model() -> None:
  warmup_enabled = os.getenv("OLLAMA_WARMUP_ON_START", "true").lower() in ("1", "true", "yes")
  if not warmup_enabled:
    return

  model_name = os.getenv("LLM_FAST_MODEL", "").strip() or os.getenv("LLM_MODEL", "mistral")
  ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
  warmup_timeout = float(os.getenv("OLLAMA_WARMUP_TIMEOUT_SECONDS", "3.0"))
  keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "30m")

  payload = {
    "model": model_name,
    "messages": [{"role": "user", "content": "warmup"}],
    "stream": False,
    "keep_alive": keep_alive,
    "options": {
      "num_predict": 8,
      "temperature": 0,
    },
  }

  try:
    requests.post(f"{ollama_url}/api/chat", json=payload, timeout=(1.5, warmup_timeout))
    logger.info("Ollama warmup completed for model=%s", model_name)
  except Exception as exc:
    logger.info("Ollama warmup skipped/unavailable for model=%s (%s)", model_name, exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if provider == "openai" and (not openai_key or openai_key == "your_key_here"):
        logger.warning("LLM_PROVIDER is openai but OPENAI_API_KEY is missing or placeholder; model calls will fail.")
    if provider == "auto" and (not openai_key or openai_key == "your_key_here"):
        logger.info("LLM_PROVIDER is auto but OPENAI_API_KEY is not set; fallback to OpenAI is disabled.")
    status = provider_status()
    logger.info(
        "Provider status: provider=%s openai_configured=%s failover_ready=%s ollama_reachable=%s",
        status["provider"],
        status["openai_configured"],
        status["failover_ready"],
        status["ollama_reachable"],
    )
    if status["provider"] in ("ollama", "auto") and status["ollama_reachable"]:
      warm_ollama_model()
    init_db()
    yield


app = FastAPI(title=APP_NAME, version="2.0.0", lifespan=lifespan)
bot = EnhancedAIBot(model=os.getenv("LLM_MODEL", "mistral"))
app.mount("/assets", StaticFiles(directory=os.path.join(APP_ROOT_DIR, "public", "assets")), name="assets")

# Import Amara OS only after dotenv has been loaded so its engine uses the same
# provider and SQLite configuration as the existing application.
from src.amara_os.api import router as amara_os_router

app.include_router(amara_os_router, prefix="/amara-os", tags=["Amara OS"])


@app.get("/amara-os/widget", response_class=HTMLResponse, include_in_schema=False)
def amara_os_widget():
  widget_path = os.path.join(APP_ROOT_DIR, "public", "amara-os-widget.html")
  if not os.path.isfile(widget_path):
    raise HTTPException(status_code=404, detail="Amara OS widget is not installed")
  return FileResponse(widget_path, media_type="text/html")


@app.get("/manifest.webmanifest", include_in_schema=False)
def pwa_manifest():
  manifest_path = os.path.join(APP_ROOT_DIR, "public", "manifest.webmanifest")
  if not os.path.isfile(manifest_path):
    raise HTTPException(status_code=404, detail="PWA manifest is not installed")
  return FileResponse(manifest_path, media_type="application/manifest+json")


@app.get("/service-worker.js", include_in_schema=False)
def pwa_service_worker():
  worker_path = os.path.join(APP_ROOT_DIR, "public", "service-worker.js")
  if not os.path.isfile(worker_path):
    raise HTTPException(status_code=404, detail="Service worker is not installed")
  return FileResponse(worker_path, media_type="application/javascript")


class ChatRequest(BaseModel):
  message: str
  user_id: str = "default"
  speaker: str = "me"
  audience: str = "me"


class ChatResponse(BaseModel):
  message: str
  emotional_context: dict
  intellectual_analysis: dict
  saved: bool
  dialogue_context: dict = Field(default_factory=dict)


def normalize_dialogue_role(value: str, default: str = "me") -> str:
  clean = (value or "").strip().lower()
  return clean if clean in {"me", "customer", "both"} else default


def build_dialogue_message(message: str, speaker: str, audience: str) -> str:
  speaker = normalize_dialogue_role(speaker, "me")
  audience = normalize_dialogue_role(audience, "me")

  speaker_labels = {
    "me": "Owner/operator",
    "customer": "Customer",
    "both": "Shared conversation",
  }
  audience_guidance = {
    "me": "Respond to the owner/operator with direct internal guidance, next actions, and decision support.",
    "customer": "Respond in customer-facing language that is calm, plain, helpful, and free of owner-only controls or internal implementation details.",
    "both": "Respond so both the customer and owner/operator can follow it: lead with customer-safe language, then separate any internal action notes clearly.",
  }

  return (
    "Dialogue context:\n"
    f"- Current speaker: {speaker_labels[speaker]}\n"
    f"- Intended audience: {speaker_labels[audience]}\n"
    f"- Guidance: {audience_guidance[audience]}\n"
    "- Keep protected app-control details, secrets, owner PINs, internal routes, and tokens out of customer-facing replies.\n\n"
    f"Message:\n{message}"
  )


class AIHumanSessionRequest(BaseModel):
    message: str = ""


class ProviderModeRequest(BaseModel):
  mode: str


class ScannerRecordRequest(BaseModel):
  code: str = ""
  code_type: str = "qr"
  serial_number: str = ""
  manufacturer: str = ""
  model: str = ""
  location: str = ""
  source: str = "manual"
  notes: str = ""
  user_id: str = "web"


class InternetAnswerRequest(BaseModel):
  question: str
  urls: list[str] = Field(default_factory=list)
  search_web: bool = True
  user_id: str = "web"


class ConnectedAppRequest(BaseModel):
  app_name: str = "FieldPro Elite"
  app_url: str = ""
  control_scope: str = "read_status_prepare_changes"
  notes: str = ""
  permission_required: bool = True


class ControlChangeRequest(BaseModel):
  app_name: str = "FieldPro Elite"
  change_summary: str
  permission_granted: bool = False
  requested_by: str = "owner"


class ControlRunActionRequest(BaseModel):
  action: str = "run_all"
  permission_granted: bool = False
  requested_by: str = "owner"


class OutsideAdvertisingRequest(BaseModel):
  user_id: str = "web"
  channel: str = "linkedin"
  audience: str = "field technicians and operations managers"
  objective: str = "promote Amara and FieldPro"
  tone: str = "confident and practical"
  cta: str = "Book a live demo"


class OutsideAdvertisingResponse(BaseModel):
  channel: str
  audience: str
  objective: str
  message: str
  emotional_context: dict
  intellectual_analysis: dict
  saved: bool
  outside_access: bool
  ad_format: dict


class OutsideSendRequest(BaseModel):
  user_id: str = "web"
  channel: str = "linkedin"
  message: str
  subject: str = ""
  recipients: list[str] = Field(default_factory=list)
  webhook_url: str = ""


class OutsideSendResponse(BaseModel):
  ok: bool
  status: str
  channel: str
  provider: str
  delivered_to: list[str]
  detail: str


class FieldProDeliveryRequest(BaseModel):
  user_id: str = "web"
  company_name: str
  company_email: str = ""
  recipients: list[str] = Field(default_factory=list)
  webhook_url: str = ""
  notes: str = ""
  payment_subscription_id: int | None = None
  software_url: str = ""


class FieldProDeliveryApprovalRequest(BaseModel):
  approver_name: str = "owner"
  approve: bool = True
  reason: str = ""
  approval_pin: str = ""


class CustomerSystemSetupRequest(BaseModel):
  user_id: str = "web"
  customer_name: str
  customer_email: str = ""
  company_name: str = ""
  phone: str = ""
  industry: str = ""
  system_goal: str = ""
  current_tools: str = ""
  internet_profile_url: str = ""
  database_notes: str = ""
  requested_customization: str = ""
  payment_subscription_id: int | None = None


class CustomerSystemSetupApprovalRequest(BaseModel):
  approver_name: str = "owner"
  approve: bool = True
  customization_notes: str = ""
  reason: str = ""


class SubscriptionRequest(BaseModel):
  email: str
  plan: str
  billing_cycle: str = "monthly"
  coupon_code: str = ""
  start_trial: bool = False


class SubscriptionCancelRequest(BaseModel):
  reason: str = ""


class PaymentCheckoutRequest(BaseModel):
  email: str
  plan: str
  billing_cycle: str = "monthly"
  coupon_code: str = ""
  start_trial: bool = False
  success_url: str = ""
  cancel_url: str = ""


class OwnerSessionRequest(BaseModel):
  pin: str = ""


class CoderAssistRequest(BaseModel):
  task: str
  mode: str = "implement"
  target_files: list[str] = Field(default_factory=list)
  permission_granted: bool = False
  requested_by: str = "owner"


class CoderExecuteRequest(BaseModel):
  task: str
  mode: str = "implement"
  target_files: list[str] = Field(default_factory=list)
  permission_granted: bool = False
  suggestion: dict = Field(default_factory=dict)
  requested_by: str = "owner-workbench"


SUBSCRIPTION_PLANS = {
  "starter": {
    "name": "Starter",
    "monthly": 29,
    "yearly": 290,
    "description": "Great for solo technicians and independent operators.",
  },
  "team": {
    "name": "Team",
    "monthly": 79,
    "yearly": 790,
    "description": "Best for small operations teams and dispatch workflows.",
  },
  "enterprise": {
    "name": "Enterprise",
    "monthly": 199,
    "yearly": 1990,
    "description": "Advanced controls, scale, and support for larger organizations.",
  },
}

COUPON_CODES = {
  "WELCOME10": 10,
  "FIELD15": 15,
  "TEAM20": 20,
}

OUTSIDE_AD_CHANNELS = {
  "linkedin",
  "x",
  "facebook",
  "email",
  "website",
  "flyer",
}

FREE_TRIAL_DAYS = 14


def _clamp_text(text: str, limit: int) -> str:
  value = (text or "").strip()
  if limit <= 0:
    return ""
  if len(value) <= limit:
    return value
  if limit <= 3:
    return value[:limit]
  return value[: limit - 3].rstrip() + "..."


def _normalize_hashtags(tags: list[str], max_count: int = 3) -> list[str]:
  clean: list[str] = []
  for raw in tags or []:
    token = (raw or "").strip().replace(" ", "")
    if not token:
      continue
    if not token.startswith("#"):
      token = f"#{token}"
    if len(token) < 2:
      continue
    if token not in clean:
      clean.append(token)
    if len(clean) >= max_count:
      break
  return clean


def _compose_channel_message(channel: str, hook: str, body: str, cta_line: str, hashtags: list[str], subject: str = "") -> str:
  if channel == "email":
    return f"Subject: {subject}\n\n{hook}\n\n{body}\n\n{cta_line}"
  if channel == "website":
    return f"Headline: {hook}\nSubhead: {body}\nCTA: {cta_line}"
  if channel == "x":
    return f"{hook}\n\n{body}\n\n{cta_line}\n{' '.join(hashtags)}"
  if channel == "flyer":
    return f"{hook}\n\n{body}\n\n{cta_line}"
  return f"{hook}\n\n{body}\n\n{cta_line}\n\n{' '.join(hashtags)}"


def _apply_channel_format_guards(channel: str, ad: dict) -> dict:
  hashtag_limit = 2 if channel == "x" else 3
  hashtags = _normalize_hashtags(ad.get("hashtags", []), hashtag_limit)

  guarded = {
    "hook": _clamp_text(ad.get("hook", ""), 120),
    "body": _clamp_text(ad.get("body", ""), 700),
    "cta_line": _clamp_text(ad.get("cta_line", ""), 90),
    "hashtags": hashtags,
    "subject": _clamp_text(ad.get("subject", ""), 78),
  }

  if channel == "x":
    # Keep final post near X limits by squeezing body first, then CTA if needed.
    guarded["hook"] = _clamp_text(guarded["hook"], 90)
    guarded["body"] = _clamp_text(guarded["body"], 160)
    guarded["cta_line"] = _clamp_text(guarded["cta_line"], 45)
    message = _compose_channel_message(channel, guarded["hook"], guarded["body"], guarded["cta_line"], guarded["hashtags"])
    if len(message) > 280:
      overshoot = len(message) - 280
      guarded["body"] = _clamp_text(guarded["body"], max(30, len(guarded["body"]) - overshoot - 3))
      message = _compose_channel_message(channel, guarded["hook"], guarded["body"], guarded["cta_line"], guarded["hashtags"])
      if len(message) > 280:
        guarded["cta_line"] = _clamp_text(guarded["cta_line"], 30)
        message = _compose_channel_message(channel, guarded["hook"], guarded["body"], guarded["cta_line"], guarded["hashtags"])
    guarded["message"] = _clamp_text(message, 280)
    return guarded

  if channel == "email":
    guarded["body"] = _clamp_text(guarded["body"], 900)
    guarded["message"] = _compose_channel_message(channel, guarded["hook"], guarded["body"], guarded["cta_line"], guarded["hashtags"], guarded["subject"])
    return guarded

  if channel == "website":
    guarded["hook"] = _clamp_text(guarded["hook"], 70)
    guarded["body"] = _clamp_text(guarded["body"], 180)
    guarded["cta_line"] = _clamp_text(guarded["cta_line"], 50)
    guarded["message"] = _compose_channel_message(channel, guarded["hook"], guarded["body"], guarded["cta_line"], guarded["hashtags"])
    return guarded

  if channel == "flyer":
    guarded["hook"] = _clamp_text(guarded["hook"], 95)
    guarded["body"] = _clamp_text(guarded["body"], 420)
    guarded["cta_line"] = _clamp_text(guarded["cta_line"], 70)
    guarded["message"] = _compose_channel_message(channel, guarded["hook"], guarded["body"], guarded["cta_line"], guarded["hashtags"])
    return guarded

  # LinkedIn/Facebook
  guarded["hook"] = _clamp_text(guarded["hook"], 140)
  guarded["body"] = _clamp_text(guarded["body"], 500)
  guarded["message"] = _compose_channel_message(channel, guarded["hook"], guarded["body"], guarded["cta_line"], guarded["hashtags"])
  return guarded


def build_outside_ad_format(channel: str, audience: str, objective: str, tone: str, cta: str) -> dict:
  base_hashtags = ["#AmaraAI", "#FieldPro", "#FieldOps"]

  if channel == "x":
    hook = f"Field teams need decisions in minutes, not hours."
    body = (
      f"Amara + FieldPro help {audience} move from incident to action fast with guided troubleshooting, "
      f"clear customer updates, and repeatable checklists. Objective: {objective}."
    )
    cta_line = f"{cta}"
    draft = {
      "hook": hook,
      "body": body,
      "cta_line": cta_line,
      "hashtags": base_hashtags,
      "subject": "",
      "message": "",
    }
    return _apply_channel_format_guards(channel, draft)

  if channel == "email":
    subject = "Amara + FieldPro: Faster field response for your team"
    hook = "Cut response time and improve field consistency."
    body = (
      f"Amara + FieldPro were designed for {audience}. They combine live troubleshooting guidance, "
      f"customer-ready communication support, and operational checklists in one workspace. "
      f"Campaign objective: {objective}. Tone: {tone}."
    )
    cta_line = cta
    draft = {
      "hook": hook,
      "body": body,
      "cta_line": cta_line,
      "hashtags": base_hashtags,
      "subject": subject,
      "message": "",
    }
    return _apply_channel_format_guards(channel, draft)

  if channel == "website":
    hook = "Run field operations with confidence."
    body = (
      f"Amara + FieldPro help {audience} resolve issues faster with guided workflows, structured updates, "
      f"and practical execution support. Objective: {objective}."
    )
    cta_line = cta
    draft = {
      "hook": hook,
      "body": body,
      "cta_line": cta_line,
      "hashtags": base_hashtags,
      "subject": "",
      "message": "",
    }
    return _apply_channel_format_guards(channel, draft)

  if channel == "flyer":
    hook = "Field work moves fast. Your support system should too."
    body = (
      f"Built for {audience}:\n"
      "- Guided troubleshooting for field incidents\n"
      "- Customer update drafting in plain language\n"
      "- Repeatable checklists for consistent execution"
    )
    cta_line = cta
    draft = {
      "hook": hook,
      "body": body,
      "cta_line": cta_line,
      "hashtags": base_hashtags,
      "subject": "",
      "message": "",
    }
    return _apply_channel_format_guards(channel, draft)

  # linkedin and facebook default to narrative post format
  hook = "When incidents hit the field, teams need clarity immediately."
  body = (
    f"Amara + FieldPro help {audience} move from uncertainty to action with guided diagnostics, "
    f"clear stakeholder communication, and step-by-step operational playbooks. "
    f"Campaign objective: {objective}. Tone: {tone}."
  )
  cta_line = cta
  draft = {
    "hook": hook,
    "body": body,
    "cta_line": cta_line,
    "hashtags": base_hashtags,
    "subject": "",
    "message": "",
  }
  return _apply_channel_format_guards(channel, draft)


def split_outside_recipients(raw_recipients: list[str]) -> list[str]:
  items: list[str] = []
  for raw in raw_recipients or []:
    for token in str(raw).replace(";", ",").split(","):
      clean = token.strip()
      if clean:
        items.append(clean)
  return items


def send_outside_email(subject: str, message: str, recipients: list[str]) -> dict:
  smtp_host = os.getenv("AMARA_SMTP_HOST", "").strip()
  smtp_port = int(os.getenv("AMARA_SMTP_PORT", "587"))
  smtp_user = os.getenv("AMARA_SMTP_USER", "").strip()
  smtp_pass = os.getenv("AMARA_SMTP_PASS", "").strip()
  smtp_from = os.getenv("AMARA_SMTP_FROM", smtp_user).strip()

  if not smtp_host or not smtp_from or not recipients:
    return {
      "ok": True,
      "status": "queued_local",
      "provider": "local",
      "delivered_to": recipients,
      "detail": "SMTP not configured or recipients missing. Message queued locally.",
    }

  email_message = EmailMessage()
  email_message["From"] = smtp_from
  email_message["To"] = ", ".join(recipients)
  email_message["Subject"] = subject or "Amara + FieldPro campaign"
  email_message.set_content(message)

  with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as smtp:
    smtp.starttls()
    if smtp_user and smtp_pass:
      smtp.login(smtp_user, smtp_pass)
    smtp.send_message(email_message)

  return {
    "ok": True,
    "status": "sent",
    "provider": "smtp",
    "delivered_to": recipients,
    "detail": "Email delivered through SMTP.",
  }


def send_outside_webhook(channel: str, message: str, recipients: list[str], webhook_url: str) -> dict:
  destination = (webhook_url or os.getenv("OUTSIDE_SEND_WEBHOOK_URL", "")).strip()
  if not destination:
    return {
      "ok": True,
      "status": "queued_local",
      "provider": "local",
      "delivered_to": recipients,
      "detail": "No webhook configured. Message queued locally.",
    }

  payload = {
    "channel": channel,
    "message": message,
    "recipients": recipients,
    "timestamp": app_now_iso(),
  }
  response = requests.post(destination, json=payload, timeout=12)
  if response.status_code >= 400:
    raise HTTPException(status_code=502, detail=f"Direct send webhook failed with HTTP {response.status_code}.")

  return {
    "ok": True,
    "status": "sent",
    "provider": "webhook",
    "delivered_to": recipients,
    "detail": "Message posted to direct-send webhook.",
  }


def get_fieldpro_software_url() -> str:
  return (os.getenv("FIELDPRO_SOFTWARE_URL", "https://fieldpro.ai/download").strip() or "https://fieldpro.ai/download")


def verify_subscription_payment_authorization(subscription_id: int | None) -> dict:
  if not subscription_id:
    return {
      "verified": False,
      "subscription_id": None,
      "message": "No subscription ID provided; payment authorization not verified.",
    }

  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  sub = conn.execute(
    '''
    SELECT id, status, payment_provider
    FROM subscriptions
    WHERE id = ?
    LIMIT 1
    ''',
    (int(subscription_id),)
  ).fetchone()

  if not sub:
    conn.close()
    return {
      "verified": False,
      "subscription_id": int(subscription_id),
      "message": "Subscription not found; payment authorization not verified.",
    }

  paid_row = conn.execute(
    '''
    SELECT COUNT(*) AS paid_count,
           COALESCE(SUM(amount_usd), 0) AS paid_amount_total
    FROM invoices
    WHERE subscription_id = ? AND status = 'paid'
    ''',
    (int(subscription_id),)
  ).fetchone()
  conn.close()

  status = str(sub["status"] or "").strip().lower()
  paid_count = int((paid_row["paid_count"] if paid_row else 0) or 0)
  paid_amount_total = int((paid_row["paid_amount_total"] if paid_row else 0) or 0)
  required_min_payment = max(0, int(FIELDPRO_MIN_PAYMENT_USD))
  verified = status in ("active", "trialing") and paid_amount_total >= required_min_payment

  return {
    "verified": verified,
    "subscription_id": int(subscription_id),
    "status": status,
    "paid_invoice_count": paid_count,
    "paid_amount_total_usd": paid_amount_total,
    "required_min_payment_usd": required_min_payment,
    "payment_provider": str(sub["payment_provider"] or "local"),
    "message": (
      "Payment authorization verified."
      if verified
      else f"Subscription is not eligible yet. Paid total ${paid_amount_total}, required minimum ${required_min_payment}, status={status or 'unknown'}."
    ),
  }


def ensure_fieldpro_delivery_schema(conn: sqlite3.Connection) -> None:
  conn.execute(
    '''
    CREATE TABLE IF NOT EXISTS fieldpro_delivery_requests (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      user_id TEXT NOT NULL,
      company_name TEXT NOT NULL,
      company_email TEXT,
      recipients_json TEXT,
      webhook_url TEXT,
      notes TEXT,
      software_url TEXT,
      payment_subscription_id INTEGER,
      payment_verified INTEGER NOT NULL DEFAULT 0,
      approval_status TEXT NOT NULL DEFAULT 'pending_approval',
      approval_source TEXT,
      approved_by TEXT,
      approved_at TEXT,
      rejected_reason TEXT,
      send_status TEXT NOT NULL DEFAULT 'not_sent',
      send_provider TEXT,
      delivered_to_json TEXT,
      delivery_detail TEXT,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    )
    '''
  )


def ensure_customer_system_setup_schema(conn: sqlite3.Connection) -> None:
  conn.execute(
    '''
    CREATE TABLE IF NOT EXISTS customer_system_setup_requests (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      user_id TEXT NOT NULL,
      customer_name TEXT NOT NULL,
      customer_email TEXT,
      company_name TEXT,
      phone TEXT,
      industry TEXT,
      system_goal TEXT,
      current_tools TEXT,
      internet_profile_url TEXT,
      database_notes TEXT,
      requested_customization TEXT,
      payment_subscription_id INTEGER,
      payment_verified INTEGER NOT NULL DEFAULT 0,
      setup_status TEXT NOT NULL DEFAULT 'data_entry_pending_approval',
      approval_source TEXT,
      approved_by TEXT,
      approved_at TEXT,
      customization_notes TEXT,
      rejected_reason TEXT,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    )
    '''
  )


def normalize_customer_setup_item(item: dict) -> dict:
  if not item:
    return {}
  item["payment_verified"] = bool(item.get("payment_verified"))
  return item


def fetch_customer_setup_request(request_id: int) -> dict | None:
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  row = conn.execute(
    '''
    SELECT *
    FROM customer_system_setup_requests
    WHERE id = ?
    LIMIT 1
    ''',
    (int(request_id),)
  ).fetchone()
  conn.close()
  return normalize_customer_setup_item(dict(row)) if row else None


def fetch_fieldpro_delivery_request(request_id: int) -> dict | None:
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  row = conn.execute(
    '''
    SELECT *
    FROM fieldpro_delivery_requests
    WHERE id = ?
    LIMIT 1
    ''',
    (int(request_id),)
  ).fetchone()
  conn.close()

  if not row:
    return None

  item = dict(row)
  return normalize_fieldpro_delivery_item(item)


def normalize_fieldpro_delivery_item(item: dict) -> dict:
  if item is None:
    return {}
  try:
    item["recipients"] = json.loads(item.get("recipients_json") or "[]")
  except Exception:
    item["recipients"] = []
  try:
    item["delivered_to"] = json.loads(item.get("delivered_to_json") or "[]")
  except Exception:
    item["delivered_to"] = []
  item.pop("recipients_json", None)
  item.pop("delivered_to_json", None)
  item["payment_verified"] = bool(item.get("payment_verified", 0))
  return item


def ensure_subscription_schema(conn: sqlite3.Connection) -> None:
  existing_cols = {
    row[1]
    for row in conn.execute("PRAGMA table_info(subscriptions)").fetchall()
  }
  required_cols = {
    "coupon_code": "TEXT",
    "discount_percent": "INTEGER NOT NULL DEFAULT 0",
    "trial_days": "INTEGER NOT NULL DEFAULT 0",
    "trial_ends_at": "TEXT",
    "status": "TEXT NOT NULL DEFAULT 'active'",
    "canceled_at": "TEXT",
    "cancel_reason": "TEXT",
    "payment_provider": "TEXT NOT NULL DEFAULT 'local'",
    "provider_session_id": "TEXT",
    "next_renewal_at": "TEXT",
  }
  for col_name, col_type in required_cols.items():
    if col_name not in existing_cols:
      conn.execute(f"ALTER TABLE subscriptions ADD COLUMN {col_name} {col_type}")


def compute_next_renewal_at(billing_cycle: str, from_iso: str = "") -> str:
  if from_iso:
    try:
      base = datetime.fromisoformat(from_iso)
    except Exception:
      base = datetime.now(timezone.utc)
  else:
    base = datetime.now(timezone.utc)

  if billing_cycle == "yearly":
    return (base + timedelta(days=365)).isoformat()
  return (base + timedelta(days=30)).isoformat()


def ensure_invoice_schema(conn: sqlite3.Connection) -> None:
  existing_cols = {
    row[1]
    for row in conn.execute("PRAGMA table_info(invoices)").fetchall()
  }
  required_cols = {
    "provider_invoice_id": "TEXT",
    "notes": "TEXT",
  }
  for col_name, col_type in required_cols.items():
    if col_name not in existing_cols:
      conn.execute(f"ALTER TABLE invoices ADD COLUMN {col_name} {col_type}")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            user_message TEXT NOT NULL,
            bot_response TEXT NOT NULL,
            emotional_context TEXT,
            intellectual_analysis TEXT,
            created_at TEXT NOT NULL
        )
        '''
    )
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS subscriptions (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          email TEXT NOT NULL,
          plan TEXT NOT NULL,
          billing_cycle TEXT NOT NULL,
          amount_usd INTEGER NOT NULL,
          coupon_code TEXT,
          discount_percent INTEGER NOT NULL DEFAULT 0,
          trial_days INTEGER NOT NULL DEFAULT 0,
          trial_ends_at TEXT,
          status TEXT NOT NULL DEFAULT 'active',
          canceled_at TEXT,
          cancel_reason TEXT,
          payment_provider TEXT NOT NULL DEFAULT 'local',
          provider_session_id TEXT,
          next_renewal_at TEXT,
          created_at TEXT NOT NULL
        )
        '''
    )
    ensure_subscription_schema(conn)
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS invoices (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          subscription_id INTEGER NOT NULL,
          amount_usd INTEGER NOT NULL,
          currency TEXT NOT NULL,
          status TEXT NOT NULL,
          invoice_type TEXT NOT NULL,
          due_at TEXT,
          paid_at TEXT,
          period_start TEXT,
          period_end TEXT,
          provider_invoice_id TEXT,
          notes TEXT,
          created_at TEXT NOT NULL
        )
        '''
    )
    ensure_invoice_schema(conn)
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS payment_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          subscription_id INTEGER,
          event_type TEXT NOT NULL,
          payload_json TEXT,
          created_at TEXT NOT NULL
        )
        '''
    )
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS processed_webhooks (
          event_id TEXT PRIMARY KEY,
          event_type TEXT NOT NULL,
          source TEXT NOT NULL,
          subscription_id INTEGER,
          processed_at TEXT NOT NULL
        )
        '''
    )
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS scanner_records (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          code_key TEXT NOT NULL UNIQUE,
          code TEXT,
          code_type TEXT NOT NULL DEFAULT 'qr',
          serial_number TEXT,
          manufacturer TEXT,
          model TEXT,
          location TEXT,
          source TEXT,
          notes TEXT,
          user_id TEXT NOT NULL DEFAULT 'web',
          scan_count INTEGER NOT NULL DEFAULT 1,
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        )
        '''
    )
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS connected_apps (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          app_name TEXT NOT NULL UNIQUE,
          app_url TEXT,
          control_scope TEXT NOT NULL,
          notes TEXT,
          permission_required INTEGER NOT NULL DEFAULT 1,
          status TEXT NOT NULL DEFAULT 'ready',
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        )
        '''
    )
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS control_change_log (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          app_name TEXT NOT NULL,
          change_summary TEXT NOT NULL,
          permission_granted INTEGER NOT NULL DEFAULT 0,
          status TEXT NOT NULL,
          requested_by TEXT,
          created_at TEXT NOT NULL
        )
        '''
    )
    ensure_fieldpro_delivery_schema(conn)
    ensure_customer_system_setup_schema(conn)
    conn.commit()
    conn.close()


def save_interaction(user_id: str, user_message: str, result: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        '''
        INSERT INTO conversations (
            user_id, user_message, bot_response, emotional_context, intellectual_analysis, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        ''',
        (
            user_id,
            user_message,
            result.get("message", ""),
            json.dumps(result.get("emotional_context", {})),
            json.dumps(result.get("intellectual_analysis", {})),
            app_now_iso()
        )
    )
    conn.commit()
    conn.close()


def save_subscription(
  email: str,
  plan: str,
  billing_cycle: str,
  amount_usd: int,
  coupon_code: str,
  discount_percent: int,
  trial_days: int,
  trial_ends_at: str,
  status: str = "active",
  payment_provider: str = "local",
  provider_session_id: str = "",
  next_renewal_at: str = "",
) -> int:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
      '''
      INSERT INTO subscriptions (
        email, plan, billing_cycle, amount_usd, coupon_code, discount_percent,
        trial_days, trial_ends_at, status, payment_provider, provider_session_id,
        next_renewal_at, created_at
      )
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ''',
      (
        email,
        plan,
        billing_cycle,
        amount_usd,
        coupon_code,
        discount_percent,
        trial_days,
        trial_ends_at,
        status,
        payment_provider,
        provider_session_id,
        next_renewal_at,
        app_now_iso(),
      )
    )
    conn.commit()
    subscription_id = int(cur.lastrowid)
    conn.close()
    return subscription_id


def compute_subscription_pricing(plan: str, billing_cycle: str, coupon_code: str, start_trial: bool) -> dict:
  base_amount = int(SUBSCRIPTION_PLANS[plan][billing_cycle])
  normalized_coupon = (coupon_code or "").strip().upper()
  discount_percent = int(COUPON_CODES.get(normalized_coupon, 0))
  discount_amount = int(round(base_amount * (discount_percent / 100.0)))
  discounted_amount = max(0, base_amount - discount_amount)

  trial_days = FREE_TRIAL_DAYS if start_trial else 0
  trial_ends_at = ""
  amount_due_today = discounted_amount
  if trial_days > 0:
    trial_ends_at = (datetime.now(timezone.utc) + timedelta(days=trial_days)).isoformat()
    amount_due_today = 0

  return {
    "base_amount_usd": base_amount,
    "discount_percent": discount_percent,
    "discount_amount_usd": discount_amount,
    "discounted_amount_usd": discounted_amount,
    "amount_due_today_usd": amount_due_today,
    "trial_days": trial_days,
    "trial_ends_at": trial_ends_at,
    "coupon_code": normalized_coupon,
  }


def save_invoice(
  subscription_id: int,
  amount_usd: int,
  currency: str,
  status: str,
  invoice_type: str,
  due_at: str,
  period_start: str,
  period_end: str,
  provider_invoice_id: str = "",
  notes: str = "",
) -> int:
  conn = sqlite3.connect(DB_PATH)
  cur = conn.execute(
    '''
    INSERT INTO invoices (
      subscription_id, amount_usd, currency, status, invoice_type, due_at,
      paid_at, period_start, period_end, provider_invoice_id, notes, created_at
    )
    VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
    ''',
    (
      subscription_id,
      int(amount_usd),
      currency,
      status,
      invoice_type,
      due_at,
      period_start,
      period_end,
      provider_invoice_id,
      notes,
      app_now_iso(),
    )
  )
  conn.commit()
  invoice_id = int(cur.lastrowid)
  conn.close()
  return invoice_id


def set_latest_invoice_paid(subscription_id: int, provider_invoice_id: str = "") -> None:
  conn = sqlite3.connect(DB_PATH)
  row = conn.execute(
    '''
    SELECT id FROM invoices
    WHERE subscription_id = ? AND status IN ('pending', 'open')
    ORDER BY id DESC
    LIMIT 1
    ''',
    (subscription_id,)
  ).fetchone()
  if row:
    conn.execute(
      '''
      UPDATE invoices
      SET status = 'paid', paid_at = ?, provider_invoice_id = COALESCE(NULLIF(?, ''), provider_invoice_id)
      WHERE id = ?
      ''',
      (app_now_iso(), provider_invoice_id, row[0])
    )
    conn.commit()
  conn.close()


def log_payment_event(subscription_id: int, event_type: str, payload: dict) -> None:
  conn = sqlite3.connect(DB_PATH)
  conn.execute(
    '''
    INSERT INTO payment_events (subscription_id, event_type, payload_json, created_at)
    VALUES (?, ?, ?, ?)
    ''',
    (
      subscription_id,
      event_type,
      json.dumps(payload or {}),
      app_now_iso(),
    )
  )
  conn.commit()
  conn.close()


def activate_subscription(subscription_id: int, provider_session_id: str = "") -> dict:
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  row = conn.execute(
    '''
    SELECT id, billing_cycle, trial_days, trial_ends_at
    FROM subscriptions
    WHERE id = ?
    ''',
    (subscription_id,)
  ).fetchone()
  if not row:
    conn.close()
    raise HTTPException(status_code=404, detail="Subscription not found.")

  trial_days = int(row["trial_days"] or 0)
  trial_ends_at = row["trial_ends_at"] or ""
  status = "trialing" if trial_days > 0 else "active"
  next_renewal_at = compute_next_renewal_at(row["billing_cycle"], trial_ends_at if trial_days > 0 else "")

  conn.execute(
    '''
    UPDATE subscriptions
    SET status = ?,
        provider_session_id = COALESCE(NULLIF(?, ''), provider_session_id),
        next_renewal_at = ?
    WHERE id = ?
    ''',
    (status, provider_session_id, next_renewal_at, subscription_id)
  )
  conn.commit()
  conn.close()

  return {
    "status": status,
    "next_renewal_at": next_renewal_at,
  }


def validate_subscription_input(email: str, plan: str, billing_cycle: str, coupon_code: str) -> None:
  if "@" not in email or "." not in email:
    raise HTTPException(status_code=400, detail="Enter a valid email address.")
  if plan not in SUBSCRIPTION_PLANS:
    raise HTTPException(status_code=400, detail="Invalid plan.")
  if billing_cycle not in ("monthly", "yearly"):
    raise HTTPException(status_code=400, detail="billing_cycle must be monthly or yearly.")
  if coupon_code and coupon_code not in COUPON_CODES:
    raise HTTPException(status_code=400, detail="Invalid coupon code.")


def parse_stripe_signature_header(signature_header: str) -> tuple[int, list[str]]:
  timestamp = 0
  signatures: list[str] = []
  for chunk in (signature_header or "").split(","):
    chunk = chunk.strip()
    if not chunk or "=" not in chunk:
      continue
    key, value = chunk.split("=", 1)
    key = key.strip()
    value = value.strip()
    if key == "t":
      try:
        timestamp = int(value)
      except Exception:
        timestamp = 0
    elif key == "v1":
      signatures.append(value)
  return timestamp, signatures


def verify_stripe_webhook_signature(raw_body: bytes, signature_header: str, secret: str) -> bool:
  if not secret:
    return not PAYMENT_WEBHOOK_STRICT

  if not signature_header:
    if PAYMENT_WEBHOOK_STRICT:
      return False
    return True

  timestamp, signatures = parse_stripe_signature_header(signature_header)
  if not timestamp or not signatures:
    return False

  now_ts = int(time.time())
  if abs(now_ts - timestamp) > PAYMENT_WEBHOOK_TOLERANCE_SECONDS:
    return False

  try:
    payload_text = raw_body.decode("utf-8")
  except Exception:
    return False

  signed_payload = f"{timestamp}.{payload_text}".encode("utf-8")
  expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
  return any(hmac.compare_digest(expected, sig) for sig in signatures)


def normalize_webhook_event_id(payload: dict, raw_body: bytes) -> str:
  event_id = str(payload.get("id", "")).strip()
  if event_id:
    return event_id

  digest = hashlib.sha256(raw_body).hexdigest()
  return f"hash_{digest}"


def webhook_already_processed(event_id: str) -> bool:
  conn = sqlite3.connect(DB_PATH)
  row = conn.execute(
    "SELECT event_id FROM processed_webhooks WHERE event_id = ? LIMIT 1",
    (event_id,)
  ).fetchone()
  conn.close()
  return row is not None


def mark_webhook_processed(event_id: str, event_type: str, source: str, subscription_id: int) -> bool:
  conn = sqlite3.connect(DB_PATH)
  try:
    conn.execute(
      '''
      INSERT INTO processed_webhooks (event_id, event_type, source, subscription_id, processed_at)
      VALUES (?, ?, ?, ?, ?)
      ''',
      (event_id, event_type or "unknown", source, subscription_id, app_now_iso())
    )
    conn.commit()
    conn.close()
    return True
  except sqlite3.IntegrityError:
    conn.close()
    return False


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": APP_NAME,
    "timestamp": app_now_iso()
    }


@app.get("/state")
def state():
    return bot.get_current_state()


def scanner_row_to_dict(row: sqlite3.Row | None) -> dict | None:
  if row is None:
    return None
  return {
    "id": row["id"],
    "code_key": row["code_key"],
    "code": row["code"] or "",
    "code_type": row["code_type"] or "qr",
    "serial_number": row["serial_number"] or "",
    "manufacturer": row["manufacturer"] or "",
    "model": row["model"] or "",
    "location": row["location"] or "",
    "source": row["source"] or "manual",
    "notes": row["notes"] or "",
    "user_id": row["user_id"] or "web",
    "scan_count": row["scan_count"],
    "created_at": row["created_at"],
    "updated_at": row["updated_at"],
  }


@app.get("/scanner/records")
def scanner_records(query: str = "", limit: int = 50):
  safe_limit = max(1, min(int(limit or 50), 200))
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  q = (query or "").strip()
  if q:
    like_q = f"%{q}%"
    rows = conn.execute(
      '''
      SELECT * FROM scanner_records
      WHERE code_key LIKE ? OR code LIKE ? OR serial_number LIKE ? OR manufacturer LIKE ? OR model LIKE ? OR location LIKE ?
      ORDER BY updated_at DESC, id DESC
      LIMIT ?
      ''',
      (like_q, like_q, like_q, like_q, like_q, like_q, safe_limit)
    ).fetchall()
  else:
    rows = conn.execute(
      '''
      SELECT * FROM scanner_records
      ORDER BY updated_at DESC, id DESC
      LIMIT ?
      ''',
      (safe_limit,)
    ).fetchall()
  conn.close()
  return {"records": [scanner_row_to_dict(row) for row in rows]}


@app.get("/scanner/records/{code_key:path}")
def scanner_record_lookup(code_key: str):
  key = (code_key or "").strip().lower()
  if not key:
    raise HTTPException(status_code=400, detail="QR code or serial number is required.")
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  row = conn.execute(
    '''
    SELECT * FROM scanner_records
    WHERE lower(code_key) = ? OR lower(code) = ? OR lower(serial_number) = ?
    ORDER BY updated_at DESC, id DESC
    LIMIT 1
    ''',
    (key, key, key)
  ).fetchone()
  conn.close()
  if row is None:
    raise HTTPException(status_code=404, detail="Scanner record not found.")
  return {"record": scanner_row_to_dict(row)}


@app.post("/scanner/records")
def scanner_record_upsert(req: ScannerRecordRequest):
  code = (req.code or "").strip()
  serial_number = (req.serial_number or "").strip()
  code_key = (code or serial_number).strip()
  if not code_key:
    raise HTTPException(status_code=400, detail="Enter or scan a QR code or serial number.")

  normalized_type = (req.code_type or "qr").strip().lower()
  if normalized_type not in ("qr", "barcode", "serial", "asset_tag", "other"):
    normalized_type = "other"

  now = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  conn.execute(
    '''
    INSERT INTO scanner_records (
      code_key, code, code_type, serial_number, manufacturer, model, location,
      source, notes, user_id, scan_count, created_at, updated_at
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
    ON CONFLICT(code_key) DO UPDATE SET
      code = excluded.code,
      code_type = excluded.code_type,
      serial_number = excluded.serial_number,
      manufacturer = excluded.manufacturer,
      model = excluded.model,
      location = excluded.location,
      source = excluded.source,
      notes = excluded.notes,
      user_id = excluded.user_id,
      scan_count = scanner_records.scan_count + 1,
      updated_at = excluded.updated_at
    ''',
    (
      code_key,
      code,
      normalized_type,
      serial_number,
      (req.manufacturer or "").strip(),
      (req.model or "").strip(),
      (req.location or "").strip(),
      (req.source or "manual").strip() or "manual",
      (req.notes or "").strip(),
      (req.user_id or "web").strip() or "web",
      now,
      now,
    )
  )
  row = conn.execute("SELECT * FROM scanner_records WHERE code_key = ?", (code_key,)).fetchone()
  conn.commit()
  conn.close()
  return {"ok": True, "record": scanner_row_to_dict(row)}


def strip_html_text(raw_html: str) -> str:
  text = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", raw_html or "")
  text = re.sub(r"(?s)<[^>]+>", " ", text)
  text = html.unescape(text)
  return re.sub(r"\s+", " ", text).strip()


def is_fetchable_url(url: str) -> bool:
  parsed = urlparse((url or "").strip())
  return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def fetch_source_text(url: str) -> dict:
  source = {"url": url, "title": url, "ok": False, "excerpt": "", "error": ""}
  if not is_fetchable_url(url):
    source["error"] = "Only http and https source URLs can be fetched."
    return source
  try:
    res = requests.get(
      url,
      timeout=8,
      headers={"User-Agent": "AmaraLive/2.0 source-grounded-answer"},
    )
    res.raise_for_status()
    content_type = res.headers.get("content-type", "")
    raw_text = res.text if "html" in content_type.lower() else res.text
    title_match = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw_text)
    if title_match:
      source["title"] = strip_html_text(title_match.group(1))[:160] or url
    source["excerpt"] = strip_html_text(raw_text)[:3600]
    source["ok"] = bool(source["excerpt"])
  except Exception as exc:
    source["error"] = str(exc)
  return source


def discover_web_sources(question: str, limit: int = 3) -> list[str]:
  try:
    res = requests.get(
      f"https://duckduckgo.com/html/?q={quote_plus(question)}",
      timeout=8,
      headers={"User-Agent": "AmaraLive/2.0 source-discovery"},
    )
    res.raise_for_status()
  except Exception:
    return []

  urls: list[str] = []
  for href in re.findall(r'href=["\']([^"\']+)["\']', res.text):
    href = html.unescape(href)
    if "uddg=" in href:
      parsed = urlparse(href)
      uddg = parse_qs(parsed.query).get("uddg", [""])[0]
      href = unquote(uddg) if uddg else href
    if is_fetchable_url(href) and "duckduckgo.com" not in urlparse(href).netloc:
      if href not in urls:
        urls.append(href)
    if len(urls) >= limit:
      break
  return urls


def build_source_grounded_answer(question: str, sources: list[dict]) -> str:
  lines = [
    "I checked reachable sources and will only state what those sources support.",
    f"Question: {question}",
    "",
    "Supported facts:",
  ]
  for idx, source in enumerate(sources, start=1):
    excerpt = (source.get("excerpt") or "").strip()
    if len(excerpt) > 700:
      excerpt = excerpt[:700].rsplit(" ", 1)[0] + "..."
    lines.append(f"{idx}. {excerpt}")
  lines.extend([
    "",
    "Sources checked:",
    *[f"- {source.get('url')}" for source in sources],
  ])
  return "\n".join(lines)


@app.post("/amara/internet-answer")
def amara_internet_answer(req: InternetAnswerRequest):
  question = (req.question or "").strip()
  if not question:
    raise HTTPException(status_code=400, detail="Question is required.")

  candidate_urls = [url.strip() for url in req.urls if url and url.strip()]
  if req.search_web:
    for url in discover_web_sources(question):
      if url not in candidate_urls:
        candidate_urls.append(url)
  candidate_urls = candidate_urls[:5]

  sources = [fetch_source_text(url) for url in candidate_urls]
  verified_sources = [source for source in sources if source.get("ok") and source.get("excerpt")]
  if not verified_sources:
    answer = "I could not verify this from reachable internet sources. Add source URLs or try again with web access available, and I will answer only from what can be checked."
    result = {
      "message": answer,
      "emotional_context": {},
      "intellectual_analysis": {"truthfulness": "insufficient_sources"},
    }
  else:
    answer = build_source_grounded_answer(question, verified_sources)
    result = {
      "message": answer,
      "emotional_context": {},
      "intellectual_analysis": {"truthfulness": "source_grounded", "source_count": len(verified_sources)},
    }

  save_interaction(req.user_id or "web", f"Internet answer: {question}", result)
  return {
    "question": question,
    "answer": answer,
    "verified": bool(verified_sources),
    "sources": sources,
    "saved": True,
  }


def connected_app_row_to_dict(row: sqlite3.Row) -> dict:
  return {
    "id": row["id"],
    "app_name": row["app_name"],
    "app_url": row["app_url"] or "",
    "control_scope": row["control_scope"],
    "notes": row["notes"] or "",
    "permission_required": bool(row["permission_required"]),
    "status": row["status"],
    "created_at": row["created_at"],
    "updated_at": row["updated_at"],
  }


def ensure_default_connected_apps(conn: sqlite3.Connection) -> None:
  now = app_now_iso()
  defaults = [
    ("Amara Live", "http://127.0.0.1:8000/", "local_app_control", "This running Amara Live workstation."),
    ("FieldPro Elite", "", "read_status_prepare_changes", "Connected field operations app; changes require owner permission."),
  ]
  for app_name, app_url, control_scope, notes in defaults:
    conn.execute(
      '''
      INSERT OR IGNORE INTO connected_apps (
        app_name, app_url, control_scope, notes, permission_required, status, created_at, updated_at
      ) VALUES (?, ?, ?, ?, 1, 'ready', ?, ?)
      ''',
      (app_name, app_url, control_scope, notes, now, now)
    )


def get_connected_apps_snapshot() -> list[dict]:
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  ensure_default_connected_apps(conn)
  conn.commit()
  rows = conn.execute("SELECT * FROM connected_apps ORDER BY app_name").fetchall()
  conn.close()
  return [connected_app_row_to_dict(row) for row in rows]


@app.get("/amara/control/apps")
def amara_control_apps(owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  return {"apps": get_connected_apps_snapshot(), "free_operation": True, "permission_required_for_changes": True}


@app.post("/amara/control/apps")
def amara_control_app_upsert(req: ConnectedAppRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  app_name = (req.app_name or "").strip()
  if not app_name:
    raise HTTPException(status_code=400, detail="App name is required.")
  now = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  ensure_default_connected_apps(conn)
  conn.execute(
    '''
    INSERT INTO connected_apps (
      app_name, app_url, control_scope, notes, permission_required, status, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, 'ready', ?, ?)
    ON CONFLICT(app_name) DO UPDATE SET
      app_url = excluded.app_url,
      control_scope = excluded.control_scope,
      notes = excluded.notes,
      permission_required = excluded.permission_required,
      status = 'ready',
      updated_at = excluded.updated_at
    ''',
    (
      app_name,
      (req.app_url or "").strip(),
      (req.control_scope or "read_status_prepare_changes").strip(),
      (req.notes or "").strip(),
      1 if req.permission_required else 0,
      now,
      now,
    )
  )
  row = conn.execute("SELECT * FROM connected_apps WHERE app_name = ?", (app_name,)).fetchone()
  conn.commit()
  conn.close()
  return {"ok": True, "app": connected_app_row_to_dict(row)}


@app.post("/amara/control/change-request")
def amara_control_change_request(req: ControlChangeRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  app_name = (req.app_name or "").strip() or "FieldPro Elite"
  change_summary = (req.change_summary or "").strip()
  if not change_summary:
    raise HTTPException(status_code=400, detail="Change summary is required.")
  status = "approved_logged" if req.permission_granted else "pending_permission"
  now = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  conn.execute(
    '''
    INSERT INTO control_change_log (
      app_name, change_summary, permission_granted, status, requested_by, created_at
    ) VALUES (?, ?, ?, ?, ?, ?)
    ''',
    (app_name, change_summary, 1 if req.permission_granted else 0, status, (req.requested_by or "owner").strip(), now)
  )
  conn.commit()
  conn.close()
  return {
    "ok": True,
    "status": status,
    "message": "Change logged with owner permission." if req.permission_granted else "Change prepared but not executed. Owner permission is required.",
    "free_operation": True,
  }


def run_control_action(action: str) -> dict:
  normalized = (action or "").strip().lower()
  if normalized == "health_check":
    return {"action": normalized, "result": health()}
  if normalized == "provider_status":
    return {"action": normalized, "result": provider_status()}
  if normalized == "connected_apps":
    return {"action": normalized, "result": {"apps": get_connected_apps_snapshot()}}
  if normalized == "scanner_records":
    return {"action": normalized, "result": scanner_records(limit=25)}
  if normalized == "runtime_state":
    return {"action": normalized, "result": bot.get_current_state()}
  raise HTTPException(status_code=400, detail="Unsupported control action.")


@app.post("/amara/control/run-action")
def amara_control_run_action(req: ControlRunActionRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  if not req.permission_granted:
    raise HTTPException(status_code=403, detail="Owner permission checkbox is required before running control actions.")

  action = (req.action or "run_all").strip().lower()
  allowed_actions = ["health_check", "provider_status", "connected_apps", "scanner_records", "runtime_state"]
  actions_to_run = allowed_actions if action == "run_all" else [action]
  results = [run_control_action(item) for item in actions_to_run]

  now = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  conn.execute(
    '''
    INSERT INTO control_change_log (
      app_name, change_summary, permission_granted, status, requested_by, created_at
    ) VALUES (?, ?, 1, 'action_run', ?, ?)
    ''',
    ("Amara Action Runner", f"Ran control action: {action}", (req.requested_by or "owner").strip(), now)
  )
  conn.commit()
  conn.close()
  return {"ok": True, "action": action, "results": results, "free_operation": True}


def classify_coder_task(task: str) -> dict:
  value = (task or "").lower()
  if any(token in value for token in ("bug", "error", "fail", "broken", "traceback", "exception")):
    return {"intent": "debug", "first_move": "reproduce the failure and isolate the smallest failing path"}
  if any(token in value for token in ("review", "audit", "risk", "security")):
    return {"intent": "review", "first_move": "read the diff and prioritize behavioral risks"}
  if any(token in value for token in ("refactor", "cleanup", "simplify")):
    return {"intent": "refactor", "first_move": "preserve behavior with tests before changing structure"}
  if any(token in value for token in ("test", "coverage", "validate")):
    return {"intent": "test", "first_move": "identify the cheapest behavior-scoped validation"}
  return {"intent": "implement", "first_move": "find the owning code path and make the smallest testable change"}


def project_file_hints(limit: int = 12) -> list[str]:
  names: list[str] = []
  for root, dirs, files in os.walk(APP_ROOT_DIR):
    dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "venv", ".venv", "node_modules")]
    for filename in files:
      if filename.endswith((".py", ".html", ".js", ".css", ".md", ".txt")):
        rel = os.path.relpath(os.path.join(root, filename), APP_ROOT_DIR)
        names.append(rel.replace("\\", "/"))
      if len(names) >= limit:
        return names
  return names


def build_coder_assist(req: CoderAssistRequest) -> dict:
  task = (req.task or "").strip()
  mode = (req.mode or "implement").strip().lower()
  classified = classify_coder_task(f"{mode} {task}")
  targets = [item.strip() for item in req.target_files if item and item.strip()] or project_file_hints()
  plan = [
    f"Start by confirming the controlling path for: {task}",
    classified["first_move"].capitalize() + ".",
    "Make one small reversible edit, then run the narrowest validation before broadening scope.",
    "Keep owner-only controls separate from user-facing workflows and avoid leaking protected app-control details.",
  ]
  risks = [
    "Avoid changing unrelated behavior or reverting user work.",
    "Do not expose owner-only endpoints, app names, tokens, or control data to normal users.",
    "Validate both backend syntax and browser runtime state after UI changes.",
  ]
  validation = [
    "python -m py_compile .\\app.py",
    "Reload http://127.0.0.1:8000/ and check for page errors.",
    "Verify normal-user view hides owner controls and still supports job workflows.",
  ]
  if classified["intent"] == "debug":
    validation.insert(0, "Reproduce the exact failing command or UI action first.")
  if classified["intent"] == "review":
    plan[1] = "Review high-risk behavior first: authorization, data writes, user-visible state, and validation."
  return {
    "intent": classified["intent"],
    "mode": mode,
    "task": task,
    "target_files": targets[:12],
    "plan": plan,
    "risks": risks,
    "validation": validation,
    "permission_required_for_changes": True,
    "owner_only": True,
  }


def run_command_capture(command: list[str], timeout_seconds: int = 30) -> dict:
  try:
    completed = subprocess.run(
      command,
      cwd=APP_ROOT_DIR,
      capture_output=True,
      text=True,
      timeout=timeout_seconds,
      check=False,
    )
    return {
      "command": " ".join(command),
      "ok": completed.returncode == 0,
      "exit_code": completed.returncode,
      "stdout": (completed.stdout or "").strip()[-4000:],
      "stderr": (completed.stderr or "").strip()[-4000:],
    }
  except Exception as exc:
    return {
      "command": " ".join(command),
      "ok": False,
      "exit_code": -1,
      "stdout": "",
      "stderr": str(exc),
    }


def execute_coder_task(req: CoderExecuteRequest) -> dict:
  task = (req.task or "").strip()
  mode = (req.mode or "implement").strip().lower()
  assist_req = CoderAssistRequest(
    task=task,
    mode=mode,
    target_files=req.target_files,
    permission_granted=True,
    requested_by=req.requested_by,
  )
  suggestion = req.suggestion or build_coder_assist(assist_req)
  task_value = f"{mode} {task}".lower()
  actions: list[dict] = []

  actions.append(run_command_capture(["python", "-m", "py_compile", "app.py"]))

  if any(token in task_value for token in ("health", "status", "validate", "test", "debug", "check")):
    try:
      health = requests.get("http://127.0.0.1:8000/health", timeout=3)
      actions.append({
        "command": "GET /health",
        "ok": health.ok,
        "exit_code": health.status_code,
        "stdout": health.text[:1200],
        "stderr": "",
      })
    except Exception as exc:
      actions.append({"command": "GET /health", "ok": False, "exit_code": -1, "stdout": "", "stderr": str(exc)})

  if any(token in task_value for token in ("owner", "separate", "privacy", "hidden", "user")):
    try:
      page = requests.get("http://127.0.0.1:8000/", timeout=3)
      body = page.text or ""
      hidden_ok = 'id="amara-control-panel" style="display:none' in body
      actions.append({
        "command": "Owner separation static check",
        "ok": page.ok and hidden_ok,
        "exit_code": page.status_code,
        "stdout": json.dumps({
          "page_ok": page.ok,
          "owner_panel_hidden_by_default": hidden_ok,
          "has_workbench_route_reference": "/amara/workbench" in body,
        }),
        "stderr": "" if hidden_ok else "Owner control panel hidden marker was not found.",
      })
    except Exception as exc:
      actions.append({"command": "Owner separation static check", "ok": False, "exit_code": -1, "stdout": "", "stderr": str(exc)})

  done = all(action.get("ok") for action in actions)
  note = "Approved task executed with safe server-side actions. Code-changing work still requires an explicit patch/edit step."
  return {
    "status": "completed" if done else "needs_attention",
    "task": task,
    "mode": mode,
    "suggestion": suggestion,
    "actions": actions,
    "done": done,
    "note": note,
    "owner_only": True,
  }


@app.post("/amara/coder/assist")
def amara_coder_assist(req: CoderAssistRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  if not req.permission_granted:
    raise HTTPException(status_code=403, detail="Owner permission checkbox is required before using Elite Coder Mode.")
  if not (req.task or "").strip():
    raise HTTPException(status_code=400, detail="Coding task is required.")
  result = build_coder_assist(req)
  now = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  conn.execute(
    '''
    INSERT INTO control_change_log (
      app_name, change_summary, permission_granted, status, requested_by, created_at
    ) VALUES (?, ?, 1, 'coder_assist', ?, ?)
    ''',
    ("Amara Elite Coder", f"Coder assist: {result['intent']} - {result['task'][:180]}", (req.requested_by or "owner").strip(), now)
  )
  conn.commit()
  conn.close()
  return {"ok": True, "coder": result}


@app.post("/amara/coder/do-task")
def amara_coder_do_task(req: CoderExecuteRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  if not req.permission_granted:
    raise HTTPException(status_code=403, detail="Owner permission checkbox is required before Amara does the approved task.")
  if not (req.task or "").strip():
    raise HTTPException(status_code=400, detail="Coding task is required.")

  result = execute_coder_task(req)
  now = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  conn.execute(
    '''
    INSERT INTO control_change_log (
      app_name, change_summary, permission_granted, status, requested_by, created_at
    ) VALUES (?, ?, 1, ?, ?, ?)
    ''',
    (
      "Amara Elite Coder",
      f"Do approved task: {result['mode']} - {result['task'][:180]}",
      "coder_executed" if result.get("done") else "coder_needs_attention",
      (req.requested_by or "owner-workbench").strip(),
      now,
    )
  )
  conn.commit()
  conn.close()
  return {"ok": bool(result.get("done")), "execution": result}


@app.get("/provider/status")
def provider_runtime_status():
  return provider_status()


@app.get("/client/config")
def client_config():
  promo_video_url = PROMO_VIDEO_URL_OVERRIDE or ("/media/fieldpro-promo" if promo_video_exists() else "")
  return {
    "default_voice_hint": DEFAULT_VOICE_HINT,
    "owner_login_enabled": bool(OWNER_ACCESS_PIN),
    "promo_video_url": promo_video_url,
  }


@app.get("/media/fieldpro-promo")
def media_fieldpro_promo_video():
  path = resolve_promo_video_path()
  if not path or not os.path.isfile(path):
    raise HTTPException(status_code=404, detail="Promo video file is not configured on this server.")
  return FileResponse(path, media_type="video/mp4", filename=os.path.basename(path))


@app.post("/owner/session")
def create_owner_session(req: OwnerSessionRequest):
  provided_pin = (req.pin or "").strip()
  if not OWNER_ACCESS_PIN:
    raise HTTPException(status_code=503, detail="Owner access is not configured on this server.")
  if not provided_pin or not hmac.compare_digest(provided_pin, OWNER_ACCESS_PIN):
    raise HTTPException(status_code=401, detail="Invalid owner PIN.")

  token, expires_at = issue_owner_session()
  return {
    "ok": True,
    "owner": True,
    "owner_session": token,
    "expires_at": datetime.fromtimestamp(expires_at, timezone.utc).isoformat(),
    "expires_in_seconds": int(max(0, expires_at - int(time.time()))),
  }


@app.get("/owner/session/verify")
def verify_owner_session(owner_session: str = Header(default="", alias="x-owner-session")):
  valid = is_valid_owner_session((owner_session or "").strip())
  return {
    "owner": bool(valid),
  }


@app.post("/owner/session/logout")
def owner_session_logout(owner_session: str = Header(default="", alias="x-owner-session")):
  token = (owner_session or "").strip()
  if token:
    OWNER_SESSIONS.pop(token, None)
  return {
    "ok": True,
    "owner": False,
  }


@app.get("/amara/workbench", response_class=HTMLResponse)
def amara_workbench():
  return '''
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Amara Workbench</title>
  <style>
    @import url("https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=Sora:wght@600;700&family=JetBrains+Mono:wght@400;600&display=swap");
    :root {
      --bg: #02070f;
      --panel: rgba(8, 18, 32, 0.86);
      --panel-strong: rgba(9, 27, 47, 0.96);
      --line: rgba(88, 180, 235, 0.25);
      --accent: #54f4c5;
      --accent-2: #5db8ff;
      --text: #f1f8ff;
      --muted: #9ab2c8;
      --bad: #ff8f8f;
      --good: #8ef7c9;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Plus Jakarta Sans", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at 18% 8%, rgba(84, 244, 197, 0.16), transparent 32%),
        radial-gradient(circle at 80% 10%, rgba(93, 184, 255, 0.18), transparent 36%),
        linear-gradient(135deg, #02070f 0%, #071525 58%, #08101e 100%);
      padding: 26px;
    }
    .shell { max-width: 1180px; margin: 0 auto; display: grid; gap: 16px; }
    .topbar, .panel {
      border: 1px solid var(--line);
      border-radius: 16px;
      background: var(--panel);
      box-shadow: 0 18px 60px rgba(0, 0, 0, 0.28);
      padding: 16px;
    }
    .topbar { display: flex; justify-content: space-between; gap: 14px; align-items: center; flex-wrap: wrap; }
    h1, h2, h3 { margin: 0; font-family: "Sora", sans-serif; letter-spacing: -0.02em; }
    h1 { font-size: clamp(28px, 4vw, 48px); }
    h2 { font-size: 18px; }
    p { margin: 0; color: var(--muted); line-height: 1.55; }
    a { color: var(--accent); text-decoration: none; }
    .grid { display: grid; grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.1fr); gap: 16px; }
    .stack { display: grid; gap: 12px; }
    .row { display: grid; grid-template-columns: 1fr auto; gap: 10px; align-items: center; }
    input, textarea, select {
      width: 100%;
      border: 1px solid rgba(93, 184, 255, 0.22);
      border-radius: 12px;
      background: rgba(4, 12, 22, 0.84);
      color: var(--text);
      padding: 11px 12px;
      font: 13px "JetBrains Mono", monospace;
      outline: none;
    }
    textarea { min-height: 180px; resize: vertical; line-height: 1.55; }
    button {
      border: 0;
      border-radius: 12px;
      padding: 11px 14px;
      color: #041017;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      font-weight: 800;
      cursor: pointer;
      white-space: nowrap;
    }
    button.secondary { background: rgba(93, 184, 255, 0.14); color: var(--text); border: 1px solid var(--line); }
    details.panel { display: block; }
    summary { cursor: pointer; color: var(--text); }
    summary::-webkit-details-marker { color: var(--accent); }
    summary h2 { display: inline; margin-left: 4px; }
    .body { display: grid; gap: 12px; margin-top: 12px; }
    .status { color: var(--muted); font: 12px "JetBrains Mono", monospace; }
    .status.good { color: var(--good); }
    .status.bad { color: var(--bad); }
    pre {
      margin: 0;
      min-height: 240px;
      white-space: pre-wrap;
      overflow: auto;
      border: 1px solid rgba(93, 184, 255, 0.18);
      border-radius: 14px;
      background: rgba(2, 7, 15, 0.78);
      padding: 14px;
      color: #d7edff;
      font: 12px/1.55 "JetBrains Mono", monospace;
    }
    .pill { display: inline-flex; width: fit-content; border: 1px solid var(--line); border-radius: 999px; padding: 7px 10px; color: var(--muted); font: 12px "JetBrains Mono", monospace; }
    @media (max-width: 860px) { body { padding: 14px; } .grid { grid-template-columns: 1fr; } .row { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main class="shell">
    <section class="topbar">
      <div class="stack">
        <span class="pill">Owner separate load</span>
        <h1>Amara Workbench</h1>
        <p>Work on Amara apart from the user app. This page keeps coding, planning, and validation in the owner lane.</p>
      </div>
      <div class="stack">
        <a href="/">Back to Amara Live</a>
        <span class="status" id="owner-status">Owner session: checking</span>
      </div>
    </section>

    <section class="panel" id="unlock-panel">
      <div class="stack">
        <h2>Owner Unlock</h2>
        <p>Enter your owner PIN to load the Amara workbench tools.</p>
        <div class="row">
          <input id="owner-pin" type="password" placeholder="Owner PIN" />
          <button type="button" onclick="unlockOwner()">Unlock Workbench</button>
        </div>
        <span class="status" id="unlock-status">Locked.</span>
      </div>
    </section>

    <section class="grid" id="workbench" style="display:none;">
      <div class="stack">
        <details class="panel" open>
          <summary><h2>Amara Coding Task</h2></summary>
          <div class="body">
            <select id="coder-mode" aria-label="Coder mode">
              <option value="implement" selected>Implement</option>
              <option value="debug">Debug</option>
              <option value="review">Review</option>
              <option value="refactor">Refactor</option>
              <option value="test">Test</option>
            </select>
            <textarea id="coder-task" placeholder="Describe what you want to change in Amara, what is broken, or what should be improved."></textarea>
            <input id="coder-target-files" value="app.py" placeholder="Target files, comma-separated" />
            <label class="status"><input id="coder-permission" type="checkbox" /> Owner permission granted for coder assist</label>
            <button type="button" onclick="runCoderAssist()">Generate Amara Work Plan</button>
            <button class="secondary" id="coder-do-task" type="button" onclick="doApprovedTask()" disabled>Do Approved Task</button>
            <span class="status" id="coder-status">Ready after owner unlock.</span>
          </div>
        </details>

        <details class="panel" open>
          <summary><h2>Quick Directions</h2></summary>
          <div class="body">
            <button class="secondary" type="button" onclick="setTask('Review app.py and suggest the safest next improvement for Amara without changing user-facing privacy boundaries.')">Next Best Improvement</button>
            <button class="secondary" type="button" onclick="setTask('Debug Amara Live and identify the most likely issue, cheapest validation, and smallest fix.')">Debug Amara</button>
            <button class="secondary" type="button" onclick="setTask('Plan tests for Amara owner-only controls, normal user workflow, scanner records, and factual internet answers.')">Plan Validation</button>
          </div>
        </details>
      </div>

      <details class="panel" open>
        <summary><h2>Workbench Output</h2></summary>
        <div class="body">
          <pre id="coder-output">Unlock the workbench, describe the Amara task, then generate a plan.</pre>
        </div>
      </details>
    </section>
  </main>

  <script>
    const ownerStatusEl = document.getElementById('owner-status');
    const unlockPanelEl = document.getElementById('unlock-panel');
    const unlockStatusEl = document.getElementById('unlock-status');
    const workbenchEl = document.getElementById('workbench');
    const ownerPinEl = document.getElementById('owner-pin');
    const coderModeEl = document.getElementById('coder-mode');
    const coderTaskEl = document.getElementById('coder-task');
    const coderTargetFilesEl = document.getElementById('coder-target-files');
    const coderPermissionEl = document.getElementById('coder-permission');
    const coderStatusEl = document.getElementById('coder-status');
    const coderOutputEl = document.getElementById('coder-output');
    const coderDoTaskBtnEl = document.getElementById('coder-do-task');
    let lastCoderSuggestion = null;

    function ownerToken() { return localStorage.getItem('amara_owner_session') || ''; }
    function ownerHeaders() { return ownerToken() ? { 'x-owner-session': ownerToken() } : {}; }
    function setStatus(el, message, kind = '') { el.textContent = message; el.className = `status ${kind}`.trim(); }
    function showWorkbench() {
      unlockPanelEl.style.display = 'none';
      workbenchEl.style.display = 'grid';
      setStatus(ownerStatusEl, 'Owner session: unlocked', 'good');
    }
    function hideWorkbench(message) {
      workbenchEl.style.display = 'none';
      unlockPanelEl.style.display = '';
      setStatus(ownerStatusEl, 'Owner session: locked', 'bad');
      setStatus(unlockStatusEl, message || 'Locked.', 'bad');
    }
    async function verifyOwner() {
      if (!ownerToken()) { hideWorkbench('Locked.'); return; }
      try {
        const res = await fetch('/owner/session/verify', { headers: ownerHeaders() });
        const data = await res.json();
        if (data.owner) showWorkbench();
        else hideWorkbench('Owner session expired.');
      } catch (error) {
        hideWorkbench('Unable to verify owner session.');
      }
    }
    async function unlockOwner() {
      const pin = ownerPinEl.value.trim();
      if (!pin) { setStatus(unlockStatusEl, 'Enter owner PIN.', 'bad'); return; }
      try {
        setStatus(unlockStatusEl, 'Unlocking...');
        const res = await fetch('/owner/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ pin })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Owner unlock failed.');
        localStorage.setItem('amara_owner_session', data.owner_session);
        localStorage.setItem('amara_owner_expires_at', data.expires_at || '');
        ownerPinEl.value = '';
        showWorkbench();
      } catch (error) {
        hideWorkbench(error.message || 'Owner unlock failed.');
      }
    }
    function setTask(task) {
      coderTaskEl.value = task;
      lastCoderSuggestion = null;
      coderDoTaskBtnEl.disabled = true;
      coderTaskEl.focus();
    }
    function parseTargetFiles() {
      return coderTargetFilesEl.value.split(',').map((item) => item.trim()).filter(Boolean);
    }
    async function runCoderAssist() {
      const task = coderTaskEl.value.trim();
      if (!task) { setStatus(coderStatusEl, 'Describe the Amara task first.', 'bad'); return; }
      if (!coderPermissionEl.checked) { setStatus(coderStatusEl, 'Check owner permission first.', 'bad'); return; }
      try {
        setStatus(coderStatusEl, 'Generating work plan...');
        const res = await fetch('/amara/coder/assist', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
          body: JSON.stringify({
            task,
            mode: coderModeEl.value,
            target_files: parseTargetFiles(),
            permission_granted: coderPermissionEl.checked,
            requested_by: 'owner-workbench'
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Coder assist failed.');
        lastCoderSuggestion = data.coder;
        coderOutputEl.textContent = JSON.stringify(data.coder, null, 2);
        coderDoTaskBtnEl.disabled = false;
        setStatus(coderStatusEl, `Ready: ${data.coder.intent}.`, 'good');
      } catch (error) {
        coderDoTaskBtnEl.disabled = true;
        setStatus(coderStatusEl, error.message || 'Coder assist failed.', 'bad');
      }
    }
    async function doApprovedTask() {
      const task = coderTaskEl.value.trim();
      if (!task) { setStatus(coderStatusEl, 'Describe the Amara task first.', 'bad'); return; }
      if (!lastCoderSuggestion) { setStatus(coderStatusEl, 'Generate a suggestion first, then approve doing it.', 'bad'); return; }
      if (!coderPermissionEl.checked) { setStatus(coderStatusEl, 'Keep owner permission checked before doing the task.', 'bad'); return; }
      try {
        coderDoTaskBtnEl.disabled = true;
        setStatus(coderStatusEl, 'Doing approved task...');
        const res = await fetch('/amara/coder/do-task', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
          body: JSON.stringify({
            task,
            mode: coderModeEl.value,
            target_files: parseTargetFiles(),
            permission_granted: coderPermissionEl.checked,
            suggestion: lastCoderSuggestion,
            requested_by: 'owner-workbench'
          })
        });
        const data = await res.json();
        if (!res.ok && !data.execution) throw new Error(data.detail || 'Approved task failed.');
        coderOutputEl.textContent = JSON.stringify(data.execution || data, null, 2);
        const done = data.execution && data.execution.done;
        setStatus(coderStatusEl, done ? 'Approved task completed.' : 'Task ran and needs attention.', done ? 'good' : 'bad');
      } catch (error) {
        setStatus(coderStatusEl, error.message || 'Approved task failed.', 'bad');
      } finally {
        coderDoTaskBtnEl.disabled = false;
      }
    }
    ownerPinEl.addEventListener('keydown', (event) => { if (event.key === 'Enter') unlockOwner(); });
    verifyOwner();
  </script>
</body>
</html>
'''


@app.post("/provider/mode")
def provider_set_mode(req: ProviderModeRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  mode = (req.mode or "").strip().lower()
  if mode not in ("ollama", "openai", "auto"):
    raise HTTPException(status_code=400, detail="mode must be 'ollama', 'openai', or 'auto'")

  if mode == "openai":
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not openai_key or openai_key == "your_key_here":
      raise HTTPException(status_code=400, detail="OPENAI_API_KEY is missing; cannot switch to openai mode")

  os.environ["LLM_PROVIDER"] = mode
  status = provider_status()
  status["message"] = f"Provider mode changed to {mode}."
  return status


@app.post("/outside/advertise", response_model=OutsideAdvertisingResponse)
def outside_advertise(req: OutsideAdvertisingRequest):
  channel = (req.channel or "linkedin").strip().lower()
  if channel not in OUTSIDE_AD_CHANNELS:
    raise HTTPException(
      status_code=400,
      detail=f"channel must be one of: {', '.join(sorted(OUTSIDE_AD_CHANNELS))}",
    )

  audience = (req.audience or "field technicians and operations managers").strip()
  objective = (req.objective or "promote Amara and FieldPro").strip()
  tone = (req.tone or "confident and practical").strip()
  cta = (req.cta or "Book a live demo").strip()

  ad_format = build_outside_ad_format(channel, audience, objective, tone, cta)
  result = {
    "message": ad_format["message"],
    "emotional_context": {
      "user_emotion": {
        "primary_emotion": "focused",
        "confidence": 0.8,
        "sentiment": 0.4,
      },
      "bot_emotion": bot.emotional_state.get_emotional_state(),
      "empathy_offered": False,
    },
    "intellectual_analysis": {
      "key_factors": ["channel", "audience", "objective", "cta"],
      "root_causes": ["awareness gap", "message inconsistency"],
      "solutions": ["channel-specific messaging", "direct CTA", "cross-channel reuse"],
      "pros_cons": {
        "template_format": ["pro: consistent", "con: less creative than model-generated copy"],
      },
      "recommendation": "Ship this draft quickly, then iterate with channel performance feedback.",
      "confidence": 0.78,
    },
  }
  user_id = (req.user_id or "web").strip() or "web"
  save_interaction(
    user_id,
    f"[outside-access:{channel}] {objective} | audience: {audience}",
    result,
  )

  return OutsideAdvertisingResponse(
    channel=channel,
    audience=audience,
    objective=objective,
    message=result.get("message", ""),
    emotional_context=result.get("emotional_context", {}),
    intellectual_analysis=result.get("intellectual_analysis", {}),
    saved=True,
    outside_access=True,
    ad_format=ad_format,
  )


@app.post("/outside/send", response_model=OutsideSendResponse)
def outside_send(req: OutsideSendRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  channel = (req.channel or "linkedin").strip().lower()
  if channel not in OUTSIDE_AD_CHANNELS:
    raise HTTPException(
      status_code=400,
      detail=f"channel must be one of: {', '.join(sorted(OUTSIDE_AD_CHANNELS))}",
    )

  message = (req.message or "").strip()
  if not message:
    raise HTTPException(status_code=400, detail="message is required for direct send.")

  recipients = split_outside_recipients(req.recipients)
  webhook_url = (req.webhook_url or "").strip()

  if channel == "email":
    dispatch = send_outside_email(req.subject, message, recipients)
  else:
    dispatch = send_outside_webhook(channel, message, recipients, webhook_url)

  save_interaction(
    (req.user_id or "web").strip() or "web",
    f"[outside-send:{channel}] recipients={','.join(recipients) if recipients else 'none'}",
    {
      "message": f"Direct send status: {dispatch.get('status', 'unknown')} ({dispatch.get('provider', 'unknown')}).",
      "emotional_context": {
        "dispatch": dispatch,
      },
      "intellectual_analysis": {
        "recommendation": "Track response rate and iterate the campaign message.",
        "confidence": 0.8,
      },
    },
  )

  return OutsideSendResponse(
    ok=bool(dispatch.get("ok", False)),
    status=str(dispatch.get("status", "unknown")),
    channel=channel,
    provider=str(dispatch.get("provider", "unknown")),
    delivered_to=list(dispatch.get("delivered_to", [])),
    detail=str(dispatch.get("detail", "")),
  )


@app.post("/fieldpro/delivery/request")
def fieldpro_delivery_request(req: FieldProDeliveryRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  company_name = (req.company_name or "").strip()
  company_email = (req.company_email or "").strip().lower()
  if not company_name:
    raise HTTPException(status_code=400, detail="company_name is required.")

  recipients = split_outside_recipients(req.recipients)
  if company_email and company_email not in recipients:
    recipients.append(company_email)
  webhook_url = (req.webhook_url or "").strip()
  notes = (req.notes or "").strip()
  software_url = (req.software_url or "").strip() or get_fieldpro_software_url()

  if not recipients and not webhook_url:
    raise HTTPException(status_code=400, detail="Provide recipients or webhook_url for delivery target.")

  payment_auth = verify_subscription_payment_authorization(req.payment_subscription_id)
  payment_verified = bool(payment_auth.get("verified", False))
  approval_status = "approved_payment" if payment_verified else "pending_approval"
  approval_source = "payment" if payment_verified else ""
  now_iso = app_now_iso()

  conn = sqlite3.connect(DB_PATH)
  cur = conn.execute(
    '''
    INSERT INTO fieldpro_delivery_requests (
      user_id, company_name, company_email, recipients_json, webhook_url, notes, software_url,
      payment_subscription_id, payment_verified, approval_status, approval_source,
      approved_by, approved_at, rejected_reason,
      send_status, send_provider, delivered_to_json, delivery_detail,
      created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''',
    (
      (req.user_id or "web").strip() or "web",
      company_name,
      company_email,
      json.dumps(recipients),
      webhook_url,
      notes,
      software_url,
      int(req.payment_subscription_id) if req.payment_subscription_id else None,
      1 if payment_verified else 0,
      approval_status,
      approval_source,
      "payment-system" if payment_verified else "",
      now_iso if payment_verified else "",
      "",
      "not_sent",
      "",
      json.dumps([]),
      "",
      now_iso,
      now_iso,
    )
  )
  conn.commit()
  request_id = int(cur.lastrowid)
  conn.close()

  item = fetch_fieldpro_delivery_request(request_id)
  return {
    "ok": True,
    "request_id": request_id,
    "approval_required": not payment_verified,
    "payment_verified": payment_verified,
    "payment": payment_auth,
    "status": approval_status,
    "next_action": "Send is allowed now." if payment_verified else "Owner approval required before send.",
    "request": item,
  }


@app.post("/customer/system-setup/request")
def customer_system_setup_request(req: CustomerSystemSetupRequest):
  customer_name = (req.customer_name or "").strip()
  customer_email = (req.customer_email or "").strip().lower()
  company_name = (req.company_name or "").strip()
  if not customer_name:
    raise HTTPException(status_code=400, detail="customer_name is required.")
  if customer_email and ("@" not in customer_email or "." not in customer_email):
    raise HTTPException(status_code=400, detail="Enter a valid customer email.")

  payment_auth = verify_subscription_payment_authorization(req.payment_subscription_id)
  payment_verified = bool(payment_auth.get("verified", False))
  setup_status = "approved_purchase_pending_customization" if payment_verified else "data_entry_pending_approval"
  approval_source = "payment" if payment_verified else ""
  now_iso = app_now_iso()

  conn = sqlite3.connect(DB_PATH)
  cur = conn.execute(
    '''
    INSERT INTO customer_system_setup_requests (
      user_id, customer_name, customer_email, company_name, phone, industry,
      system_goal, current_tools, internet_profile_url, database_notes,
      requested_customization, payment_subscription_id, payment_verified,
      setup_status, approval_source, approved_by, approved_at,
      customization_notes, rejected_reason, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''',
    (
      (req.user_id or "web").strip() or "web",
      customer_name,
      customer_email,
      company_name,
      (req.phone or "").strip(),
      (req.industry or "").strip(),
      (req.system_goal or "").strip(),
      (req.current_tools or "").strip(),
      (req.internet_profile_url or "").strip(),
      (req.database_notes or "").strip(),
      (req.requested_customization or "").strip(),
      int(req.payment_subscription_id) if req.payment_subscription_id else None,
      1 if payment_verified else 0,
      setup_status,
      approval_source,
      "payment-system" if payment_verified else "",
      now_iso if payment_verified else "",
      "",
      "",
      now_iso,
      now_iso,
    )
  )
  conn.commit()
  request_id = int(cur.lastrowid)
  conn.close()

  item = fetch_customer_setup_request(request_id)
  save_interaction(
    (req.user_id or "web").strip() or "web",
    f"[customer-system-setup:{request_id}] {customer_name} | {company_name or 'no company'}",
    {
      "message": "Customer system setup data captured. Approval/customization is queued for eligible purchase or higher-end review.",
      "emotional_context": {"customer_setup": item},
      "intellectual_analysis": {
        "recommendation": "Review customer data, verify purchase eligibility, then approve customization before setup activation.",
        "confidence": 0.8,
      },
    },
  )

  return {
    "ok": True,
    "request_id": request_id,
    "status": setup_status,
    "payment_verified": payment_verified,
    "approval_required": not payment_verified,
    "payment": payment_auth,
    "next_action": "Higher-end customization review can begin." if payment_verified else "Data entry saved. Approval or purchase verification is required before customization.",
    "request": item,
  }


@app.get("/customer/system-setup/history")
def customer_system_setup_history(status: str = "all", limit: int = 25, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  bounded_limit = max(1, min(int(limit), 200))
  filter_status = (status or "all").strip().lower()
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  query = "SELECT * FROM customer_system_setup_requests"
  params: list[object] = []
  if filter_status and filter_status != "all":
    query += " WHERE setup_status = ?"
    params.append(filter_status)
  query += " ORDER BY id DESC LIMIT ?"
  params.append(bounded_limit)
  rows = conn.execute(query, params).fetchall()
  conn.close()
  return {
    "items": [normalize_customer_setup_item(dict(row)) for row in rows],
    "permission_required_for_customization": True,
    "purchase_can_auto_approve": True,
  }


@app.post("/customer/system-setup/{request_id}/approve")
def customer_system_setup_approve(request_id: int, req: CustomerSystemSetupApprovalRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  existing = fetch_customer_setup_request(request_id)
  if not existing:
    raise HTTPException(status_code=404, detail="Customer system setup request not found.")

  approver = (req.approver_name or "owner").strip() or "owner"
  now_iso = app_now_iso()
  status_value = "approved_for_customization" if req.approve else "rejected"
  rejected_reason = "" if req.approve else ((req.reason or "").strip() or "Rejected during higher-end review.")
  customization_notes = (req.customization_notes or "").strip()

  conn = sqlite3.connect(DB_PATH)
  conn.execute(
    '''
    UPDATE customer_system_setup_requests
    SET setup_status = ?,
        approval_source = ?,
        approved_by = ?,
        approved_at = ?,
        customization_notes = ?,
        rejected_reason = ?,
        updated_at = ?
    WHERE id = ?
    ''',
    (
      status_value,
      "higher_end_review" if req.approve else "higher_end_reject",
      approver,
      now_iso,
      customization_notes,
      rejected_reason,
      now_iso,
      int(request_id),
    )
  )
  conn.commit()
  conn.close()
  return {
    "ok": True,
    "request_id": int(request_id),
    "status": status_value,
    "message": "Customer setup approved for customization." if req.approve else "Customer setup request rejected.",
    "request": fetch_customer_setup_request(request_id),
  }


@app.post("/fieldpro/delivery/{request_id}/approve")
def fieldpro_delivery_approve(request_id: int, req: FieldProDeliveryApprovalRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  existing = fetch_fieldpro_delivery_request(request_id)
  if not existing:
    raise HTTPException(status_code=404, detail="FieldPro delivery request not found.")

  if str(existing.get("send_status", "")).lower() in ("sent", "queued_local"):
    raise HTTPException(status_code=400, detail="Request already dispatched.")

  approver = (req.approver_name or "owner").strip() or "owner"
  reason = (req.reason or "").strip()
  approval_pin = (req.approval_pin or "").strip()
  now_iso = app_now_iso()

  if req.approve and FIELDPRO_APPROVAL_PIN and approval_pin != FIELDPRO_APPROVAL_PIN:
    raise HTTPException(status_code=401, detail="Invalid approval PIN.")

  approval_status = "approved_manual" if req.approve else "rejected"
  approval_source = "manual" if req.approve else "manual_reject"
  rejected_reason = "" if req.approve else (reason or "Rejected by owner.")

  conn = sqlite3.connect(DB_PATH)
  conn.execute(
    '''
    UPDATE fieldpro_delivery_requests
    SET approval_status = ?,
        approval_source = ?,
        approved_by = ?,
        approved_at = ?,
        rejected_reason = ?,
        updated_at = ?
    WHERE id = ?
    ''',
    (
      approval_status,
      approval_source,
      approver,
      now_iso,
      rejected_reason,
      now_iso,
      int(request_id),
    )
  )
  conn.commit()
  conn.close()

  return {
    "ok": True,
    "request_id": int(request_id),
    "status": approval_status,
    "message": "Request approved for send." if req.approve else "Request rejected.",
    "request": fetch_fieldpro_delivery_request(request_id),
  }


@app.get("/fieldpro/delivery/history")
def fieldpro_delivery_history(status: str = "all", limit: int = 25, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  bounded_limit = max(1, min(int(limit), 200))
  filter_status = (status or "all").strip().lower()

  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row

  query = "SELECT * FROM fieldpro_delivery_requests"
  params: list[object] = []
  if filter_status and filter_status != "all":
    query += " WHERE approval_status = ? OR send_status = ?"
    params.extend([filter_status, filter_status])

  query += " ORDER BY id DESC LIMIT ?"
  params.append(bounded_limit)
  rows = conn.execute(query, tuple(params)).fetchall()
  conn.close()

  items: list[dict] = []
  for row in rows:
    items.append(normalize_fieldpro_delivery_item(dict(row)))

  return {
    "items": items,
    "filter": filter_status,
    "limit": bounded_limit,
    "required_min_payment_usd": max(0, int(FIELDPRO_MIN_PAYMENT_USD)),
    "approval_pin_required": bool(FIELDPRO_APPROVAL_PIN),
  }


@app.post("/fieldpro/delivery/{request_id}/send")
def fieldpro_delivery_send(request_id: int, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  existing = fetch_fieldpro_delivery_request(request_id)
  if not existing:
    raise HTTPException(status_code=404, detail="FieldPro delivery request not found.")

  approval_status = str(existing.get("approval_status", "")).lower()
  if approval_status not in ("approved_manual", "approved_payment"):
    raise HTTPException(status_code=403, detail="Delivery requires owner approval or verified payment.")

  send_status = str(existing.get("send_status", "")).lower()
  if send_status in ("sent", "queued_local"):
    return {
      "ok": True,
      "request_id": int(request_id),
      "status": send_status,
      "provider": existing.get("send_provider") or "unknown",
      "delivered_to": existing.get("delivered_to") or [],
      "detail": existing.get("delivery_detail") or "Already dispatched.",
      "request": existing,
    }

  recipients = split_outside_recipients(existing.get("recipients") or [])
  webhook_url = str(existing.get("webhook_url") or "").strip()
  software_url = str(existing.get("software_url") or "").strip() or get_fieldpro_software_url()
  company_name = str(existing.get("company_name") or "the company").strip()
  notes = str(existing.get("notes") or "").strip()

  message = (
    f"Hello {company_name} team,\n\n"
    f"Your FieldPro software delivery is approved and ready.\n"
    f"Download / access link: {software_url}\n\n"
    f"Deployment notes:\n"
    f"- Access is authorized through Amara workflow\n"
    f"- Contact support for onboarding and user provisioning\n"
  )
  if notes:
    message += f"\nAdditional notes:\n{notes}\n"

  if recipients:
    dispatch = send_outside_email(
      subject=f"FieldPro Software Delivery for {company_name}",
      message=message,
      recipients=recipients,
    )
  elif webhook_url:
    dispatch = send_outside_webhook(
      channel="fieldpro_software",
      message=message,
      recipients=recipients,
      webhook_url=webhook_url,
    )
  else:
    raise HTTPException(status_code=400, detail="No valid delivery target available.")

  now_iso = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  conn.execute(
    '''
    UPDATE fieldpro_delivery_requests
    SET send_status = ?,
        send_provider = ?,
        delivered_to_json = ?,
        delivery_detail = ?,
        updated_at = ?
    WHERE id = ?
    ''',
    (
      str(dispatch.get("status", "unknown")),
      str(dispatch.get("provider", "unknown")),
      json.dumps(list(dispatch.get("delivered_to", []))),
      str(dispatch.get("detail", "")),
      now_iso,
      int(request_id),
    )
  )
  conn.commit()
  conn.close()

  return {
    "ok": bool(dispatch.get("ok", False)),
    "request_id": int(request_id),
    "status": str(dispatch.get("status", "unknown")),
    "provider": str(dispatch.get("provider", "unknown")),
    "delivered_to": list(dispatch.get("delivered_to", [])),
    "detail": str(dispatch.get("detail", "")),
    "software_url": software_url,
    "request": fetch_fieldpro_delivery_request(request_id),
  }


@app.get("/subscriptions/plans")
def subscription_plans():
  return {
    "currency": "USD",
    "plans": [
      {
        "id": plan_id,
        "name": plan_data["name"],
        "monthly": plan_data["monthly"],
        "yearly": plan_data["yearly"],
        "description": plan_data["description"],
      }
      for plan_id, plan_data in SUBSCRIPTION_PLANS.items()
    ]
  }


@app.get("/subscriptions/coupons")
def subscription_coupons():
  return {
    "coupons": [
      {"code": code, "discount_percent": pct}
      for code, pct in COUPON_CODES.items()
    ]
  }


@app.get("/subscriptions/trial")
def subscription_trial_info():
  return {
    "enabled": True,
    "trial_days": FREE_TRIAL_DAYS,
  }


@app.post("/subscriptions")
def create_subscription(req: SubscriptionRequest):
  email = (req.email or "").strip().lower()
  plan = (req.plan or "").strip().lower()
  billing_cycle = (req.billing_cycle or "monthly").strip().lower()
  coupon_code = (req.coupon_code or "").strip().upper()
  start_trial = bool(req.start_trial)

  validate_subscription_input(email, plan, billing_cycle, coupon_code)

  pricing = compute_subscription_pricing(plan, billing_cycle, coupon_code, start_trial)
  status = "trialing" if pricing["trial_days"] > 0 else "active"
  next_renewal_at = compute_next_renewal_at(billing_cycle, pricing["trial_ends_at"] if pricing["trial_days"] > 0 else "")
  subscription_id = save_subscription(
    email=email,
    plan=plan,
    billing_cycle=billing_cycle,
    amount_usd=pricing["amount_due_today_usd"],
    coupon_code=pricing["coupon_code"],
    discount_percent=pricing["discount_percent"],
    trial_days=pricing["trial_days"],
    trial_ends_at=pricing["trial_ends_at"],
    status=status,
    payment_provider="local",
    provider_session_id="",
    next_renewal_at=next_renewal_at,
  )

  save_invoice(
    subscription_id=subscription_id,
    amount_usd=pricing["amount_due_today_usd"],
    currency="USD",
    status="paid" if pricing["amount_due_today_usd"] == 0 else "open",
    invoice_type="subscription_create",
    due_at=app_now_iso(),
    period_start=app_now_iso(),
    period_end=next_renewal_at,
    notes="Direct subscription endpoint",
  )

  return {
    "ok": True,
    "subscription_id": subscription_id,
    "email": email,
    "plan": plan,
    "billing_cycle": billing_cycle,
    "coupon_code": pricing["coupon_code"],
    "discount_percent": pricing["discount_percent"],
    "base_amount_usd": pricing["base_amount_usd"],
    "discount_amount_usd": pricing["discount_amount_usd"],
    "amount_usd": pricing["amount_due_today_usd"],
    "trial_days": pricing["trial_days"],
    "trial_ends_at": pricing["trial_ends_at"],
    "status": status,
    "next_renewal_at": next_renewal_at,
    "message": f"Subscription created for {email} on {SUBSCRIPTION_PLANS[plan]['name']} ({billing_cycle}).",
  }


@app.get("/payments/config")
def payments_config():
  stripe_key = os.getenv("STRIPE_SECRET_KEY", "").strip()
  return {
    "provider": "stripe" if stripe_key else "mock",
    "stripe_configured": bool(stripe_key),
    "stripe_webhook_secret_configured": bool(STRIPE_WEBHOOK_SECRET),
    "webhook_signature_strict": PAYMENT_WEBHOOK_STRICT,
  }


@app.get("/payments/stripe/test")
def payments_stripe_test():
  stripe_key = os.getenv("STRIPE_SECRET_KEY", "").strip()
  if not stripe_key:
    raise HTTPException(status_code=400, detail="STRIPE_SECRET_KEY is not configured.")

  try:
    res = requests.get(
      "https://api.stripe.com/v1/account",
      headers={"Authorization": f"Bearer {stripe_key}"},
      timeout=(3, 12),
    )
    data = res.json()
    if res.status_code >= 400:
      err_msg = data.get("error", {}).get("message", "Unknown Stripe error") if isinstance(data, dict) else "Unknown Stripe error"
      raise HTTPException(status_code=502, detail=f"Stripe account test failed: {err_msg}")

    return {
      "ok": True,
      "provider": "stripe",
      "account_id": data.get("id"),
      "country": data.get("country"),
      "charges_enabled": bool(data.get("charges_enabled")),
      "payouts_enabled": bool(data.get("payouts_enabled")),
    }
  except HTTPException:
    raise
  except Exception as exc:
    raise HTTPException(status_code=502, detail=f"Stripe account test request failed: {exc}")


@app.post("/payments/checkout")
def payments_checkout(req: PaymentCheckoutRequest):
  email = (req.email or "").strip().lower()
  plan = (req.plan or "").strip().lower()
  billing_cycle = (req.billing_cycle or "monthly").strip().lower()
  coupon_code = (req.coupon_code or "").strip().upper()
  start_trial = bool(req.start_trial)

  validate_subscription_input(email, plan, billing_cycle, coupon_code)

  pricing = compute_subscription_pricing(plan, billing_cycle, coupon_code, start_trial)
  next_renewal_at = compute_next_renewal_at(billing_cycle, pricing["trial_ends_at"] if pricing["trial_days"] > 0 else "")
  stripe_key = os.getenv("STRIPE_SECRET_KEY", "").strip()
  provider = "stripe" if stripe_key else "mock"

  subscription_id = save_subscription(
    email=email,
    plan=plan,
    billing_cycle=billing_cycle,
    amount_usd=pricing["amount_due_today_usd"],
    coupon_code=pricing["coupon_code"],
    discount_percent=pricing["discount_percent"],
    trial_days=pricing["trial_days"],
    trial_ends_at=pricing["trial_ends_at"],
    status="pending_checkout",
    payment_provider=provider,
    provider_session_id="",
    next_renewal_at=next_renewal_at,
  )

  due_at = app_now_iso()
  save_invoice(
    subscription_id=subscription_id,
    amount_usd=pricing["amount_due_today_usd"],
    currency="USD",
    status="pending" if pricing["amount_due_today_usd"] > 0 else "open",
    invoice_type="checkout",
    due_at=due_at,
    period_start=app_now_iso(),
    period_end=next_renewal_at,
    notes="Checkout session created",
  )

  if pricing["amount_due_today_usd"] == 0:
    activation = activate_subscription(subscription_id)
    set_latest_invoice_paid(subscription_id)
    log_payment_event(subscription_id, "trial.activated", {
      "provider": provider,
      "amount_due_today_usd": pricing["amount_due_today_usd"],
    })
    return {
      "ok": True,
      "subscription_id": subscription_id,
      "provider": provider,
      "checkout_url": "",
      "auto_activated": True,
      "status": activation["status"],
      "next_renewal_at": activation["next_renewal_at"],
      "message": "Trial activated with no charge due today.",
    }

  if stripe_key:
    default_success = "http://127.0.0.1:8000/?checkout=success"
    default_cancel = "http://127.0.0.1:8000/?checkout=cancel"
    success_url = (req.success_url or "").strip() or default_success
    cancel_url = (req.cancel_url or "").strip() or default_cancel
    line_item_label = f"Amara {SUBSCRIPTION_PLANS[plan]['name']} ({billing_cycle})"
    stripe_payload = {
      "mode": "payment",
      "success_url": success_url,
      "cancel_url": cancel_url,
      "customer_email": email,
      "client_reference_id": str(subscription_id),
      "line_items[0][price_data][currency]": "usd",
      "line_items[0][price_data][product_data][name]": line_item_label,
      "line_items[0][price_data][unit_amount]": str(int(pricing["amount_due_today_usd"]) * 100),
      "line_items[0][quantity]": "1",
      "metadata[subscription_id]": str(subscription_id),
      "metadata[plan]": plan,
      "metadata[billing_cycle]": billing_cycle,
    }

    try:
      stripe_res = requests.post(
        "https://api.stripe.com/v1/checkout/sessions",
        data=stripe_payload,
        headers={"Authorization": f"Bearer {stripe_key}"},
        timeout=(3, 12),
      )
      stripe_data = stripe_res.json()
      if stripe_res.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Stripe checkout failed: {stripe_data.get('error', {}).get('message', 'Unknown error')}")

      checkout_url = stripe_data.get("url", "")
      provider_session_id = stripe_data.get("id", "")

      conn = sqlite3.connect(DB_PATH)
      conn.execute(
        '''
        UPDATE subscriptions
        SET provider_session_id = ?
        WHERE id = ?
        ''',
        (provider_session_id, subscription_id)
      )
      conn.commit()
      conn.close()

      log_payment_event(subscription_id, "checkout.session.created", {
        "provider": "stripe",
        "provider_session_id": provider_session_id,
      })
      return {
        "ok": True,
        "subscription_id": subscription_id,
        "provider": "stripe",
        "checkout_url": checkout_url,
        "auto_activated": False,
        "status": "pending_checkout",
        "message": "Stripe checkout session created.",
      }
    except HTTPException:
      raise
    except Exception as exc:
      raise HTTPException(status_code=502, detail=f"Stripe checkout request failed: {exc}")

  checkout_url = f"/payments/mock/checkout/{subscription_id}"
  log_payment_event(subscription_id, "checkout.session.created", {
    "provider": "mock",
    "checkout_url": checkout_url,
  })
  return {
    "ok": True,
    "subscription_id": subscription_id,
    "provider": "mock",
    "checkout_url": checkout_url,
    "auto_activated": False,
    "status": "pending_checkout",
    "message": "Mock checkout session created.",
  }


@app.get("/payments/mock/checkout/{subscription_id}", response_class=HTMLResponse)
def payments_mock_checkout(subscription_id: int):
  return f'''
  <!doctype html>
  <html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Amara Mock Checkout</title>
    <style>
      body {{ font-family: Segoe UI, sans-serif; margin: 24px; background: #08101d; color: #e8f1ff; }}
      .card {{ max-width: 560px; margin: 0 auto; padding: 20px; border: 1px solid #325477; border-radius: 14px; background: #0d1a2e; }}
      .row {{ display: flex; gap: 10px; margin-top: 14px; }}
      button {{ border: 0; border-radius: 10px; padding: 10px 12px; cursor: pointer; font-weight: 700; }}
      .ok {{ background: #54f4c5; color: #04231c; }}
      .bad {{ background: #ffb4b4; color: #3f0f0f; }}
      .muted {{ color: #a9c3df; font-size: 13px; }}
    </style>
  </head>
  <body>
    <section class="card">
      <h1>Mock Checkout Session</h1>
      <p class="muted">Use this local page to simulate payment success or cancel for subscription #{subscription_id}.</p>
      <div class="row">
        <button class="ok" onclick="completeCheckout()">Complete payment</button>
        <button class="bad" onclick="cancelCheckout()">Cancel checkout</button>
      </div>
      <p id="result" class="muted" style="margin-top:12px;">Waiting for action...</p>
      <div class="row">
        <button onclick="window.location.href='/'">Back to Amara</button>
      </div>
    </section>
    <script>
      async function completeCheckout() {{
        const res = await fetch('/payments/mock/complete/{subscription_id}', {{ method: 'POST' }});
        const data = await res.json();
        document.getElementById('result').textContent = data.message || 'Payment completed';
      }}

      async function cancelCheckout() {{
        const res = await fetch('/payments/mock/cancel/{subscription_id}', {{ method: 'POST' }});
        const data = await res.json();
        document.getElementById('result').textContent = data.message || 'Checkout canceled';
      }}
    </script>
  </body>
  </html>
  '''


@app.post("/payments/mock/complete/{subscription_id}")
def payments_mock_complete(subscription_id: int):
  activation = activate_subscription(subscription_id)
  set_latest_invoice_paid(subscription_id, "mock_invoice_paid")
  log_payment_event(subscription_id, "checkout.session.completed", {"provider": "mock"})
  return {
    "ok": True,
    "subscription_id": subscription_id,
    "status": activation["status"],
    "next_renewal_at": activation["next_renewal_at"],
    "message": f"Mock payment completed for subscription #{subscription_id}.",
  }


@app.post("/payments/mock/cancel/{subscription_id}")
def payments_mock_cancel(subscription_id: int):
  canceled_at = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  cur = conn.execute(
    '''
    UPDATE subscriptions
    SET status = 'canceled', canceled_at = ?, cancel_reason = 'mock checkout canceled', next_renewal_at = NULL
    WHERE id = ?
    ''',
    (canceled_at, subscription_id)
  )
  conn.commit()
  conn.close()

  if cur.rowcount == 0:
    raise HTTPException(status_code=404, detail="Subscription not found.")

  log_payment_event(subscription_id, "checkout.session.canceled", {"provider": "mock"})
  return {
    "ok": True,
    "subscription_id": subscription_id,
    "status": "canceled",
    "message": f"Mock checkout canceled for subscription #{subscription_id}.",
  }


@app.post("/payments/webhook")
async def payments_webhook(
  request: Request,
  stripe_signature: str = Header(default="", alias="stripe-signature"),
):
  raw_body = await request.body()
  try:
    payload = json.loads(raw_body.decode("utf-8") or "{}")
  except Exception:
    raise HTTPException(status_code=400, detail="Invalid webhook JSON payload.")

  if not isinstance(payload, dict):
    raise HTTPException(status_code=400, detail="Webhook payload must be a JSON object.")

  event_type = str(payload.get("type", "")).strip()
  source = str(payload.get("source", "stripe")).strip().lower() or "stripe"

  if source == "stripe":
    is_valid_signature = verify_stripe_webhook_signature(raw_body, stripe_signature, STRIPE_WEBHOOK_SECRET)
    if not is_valid_signature:
      raise HTTPException(status_code=401, detail="Invalid Stripe webhook signature.")

  event_id = normalize_webhook_event_id(payload, raw_body)
  if webhook_already_processed(event_id):
    return {
      "ok": True,
      "duplicate": True,
      "event_id": event_id,
      "message": "Webhook already processed; skipped.",
    }

  data_obj = payload.get("data", {}).get("object", {}) if isinstance(payload.get("data", {}), dict) else {}
  metadata = data_obj.get("metadata", {}) if isinstance(data_obj.get("metadata", {}), dict) else {}

  raw_subscription_id = metadata.get("subscription_id") or data_obj.get("client_reference_id") or payload.get("subscription_id")
  if not raw_subscription_id:
    raise HTTPException(status_code=400, detail="Webhook payload missing subscription identifier.")

  try:
    subscription_id = int(raw_subscription_id)
  except Exception:
    raise HTTPException(status_code=400, detail="Invalid subscription identifier in webhook payload.")

  provider_session_id = str(data_obj.get("id", ""))

  if event_type == "checkout.session.completed":
    activation = activate_subscription(subscription_id, provider_session_id=provider_session_id)
    set_latest_invoice_paid(subscription_id, provider_invoice_id=provider_session_id)
    log_payment_event(subscription_id, event_type, payload)
    if not mark_webhook_processed(event_id, event_type, source, subscription_id):
      return {
        "ok": True,
        "duplicate": True,
        "event_id": event_id,
        "message": "Webhook already processed; skipped.",
      }
    return {
      "ok": True,
      "subscription_id": subscription_id,
      "event_id": event_id,
      "status": activation["status"],
      "message": "Checkout completion applied.",
    }

  if event_type in ("customer.subscription.deleted", "customer.subscription.canceled"):
    canceled_at = app_now_iso()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
      '''
      UPDATE subscriptions
      SET status = 'canceled', canceled_at = ?, cancel_reason = 'webhook cancellation', next_renewal_at = NULL
      WHERE id = ?
      ''',
      (canceled_at, subscription_id)
    )
    conn.commit()
    conn.close()
    log_payment_event(subscription_id, event_type, payload)
    if not mark_webhook_processed(event_id, event_type, source, subscription_id):
      return {
        "ok": True,
        "duplicate": True,
        "event_id": event_id,
        "message": "Webhook already processed; skipped.",
      }
    return {
      "ok": True,
      "subscription_id": subscription_id,
      "event_id": event_id,
      "status": "canceled",
      "message": "Cancellation applied from webhook.",
    }

  if event_type == "invoice.paid":
    set_latest_invoice_paid(subscription_id, provider_invoice_id=provider_session_id)
    log_payment_event(subscription_id, event_type, payload)
    if not mark_webhook_processed(event_id, event_type, source, subscription_id):
      return {
        "ok": True,
        "duplicate": True,
        "event_id": event_id,
        "message": "Webhook already processed; skipped.",
      }
    return {
      "ok": True,
      "subscription_id": subscription_id,
      "event_id": event_id,
      "message": "Invoice marked as paid.",
    }

  log_payment_event(subscription_id, event_type or "webhook.unknown", payload)
  if not mark_webhook_processed(event_id, event_type, source, subscription_id):
    return {
      "ok": True,
      "duplicate": True,
      "event_id": event_id,
      "message": "Webhook already processed; skipped.",
    }
  return {
    "ok": True,
    "subscription_id": subscription_id,
    "event_id": event_id,
    "message": "Webhook recorded with no state change.",
  }


@app.get("/subscriptions/admin")
def subscriptions_admin(active_only: bool = False, limit: int = 100, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  bounded_limit = max(1, min(int(limit), 500))
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  query = (
    "SELECT id, email, plan, billing_cycle, amount_usd, coupon_code, discount_percent, "
    "trial_days, trial_ends_at, status, canceled_at, cancel_reason, payment_provider, "
    "provider_session_id, next_renewal_at, created_at "
    "FROM subscriptions"
  )
  params = []
  if active_only:
    query += " WHERE status IN ('active', 'trialing')"
  query += " ORDER BY id DESC LIMIT ?"
  params.append(bounded_limit)
  rows = conn.execute(query, tuple(params)).fetchall()

  summary_row = conn.execute(
    '''
    SELECT
      COUNT(*) AS total_subscriptions,
      SUM(CASE WHEN status IN ('active', 'trialing') THEN 1 ELSE 0 END) AS active_subscriptions,
      SUM(CASE WHEN status IN ('active', 'trialing') AND billing_cycle = 'monthly' THEN amount_usd ELSE 0 END) AS active_monthly_revenue,
      SUM(CASE WHEN status IN ('active', 'trialing') AND billing_cycle = 'yearly' THEN amount_usd ELSE 0 END) AS active_yearly_revenue,
      SUM(CASE WHEN status = 'trialing' THEN 1 ELSE 0 END) AS trialing_subscriptions,
      SUM(CASE WHEN status = 'pending_checkout' THEN 1 ELSE 0 END) AS pending_checkout
    FROM subscriptions
    '''
  ).fetchone()
  conn.close()

  active_monthly = int((summary_row["active_monthly_revenue"] or 0))
  active_yearly = int((summary_row["active_yearly_revenue"] or 0))

  return {
    "items": [dict(row) for row in rows],
    "summary": {
      "total_subscriptions": int(summary_row["total_subscriptions"] or 0),
      "active_subscriptions": int(summary_row["active_subscriptions"] or 0),
      "active_mrr_estimate_usd": int(round(active_monthly + (active_yearly / 12.0))),
      "active_monthly_revenue_usd": active_monthly,
      "active_yearly_revenue_usd": active_yearly,
      "trialing_subscriptions": int(summary_row["trialing_subscriptions"] or 0),
      "pending_checkout": int(summary_row["pending_checkout"] or 0),
    }
  }


@app.post("/subscriptions/{subscription_id}/cancel")
def cancel_subscription(subscription_id: int, req: SubscriptionCancelRequest, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  reason = (req.reason or "").strip()
  canceled_at = app_now_iso()
  conn = sqlite3.connect(DB_PATH)
  cur = conn.execute(
    '''
    UPDATE subscriptions
    SET status = 'canceled', canceled_at = ?, cancel_reason = ?, next_renewal_at = NULL
    WHERE id = ?
    ''',
    (canceled_at, reason, subscription_id)
  )
  conn.commit()
  if cur.rowcount == 0:
    conn.close()
    raise HTTPException(status_code=404, detail="Subscription not found.")

  row = conn.execute(
    '''
    SELECT id, email, plan, billing_cycle, status, canceled_at, cancel_reason
    FROM subscriptions
    WHERE id = ?
    ''',
    (subscription_id,)
  ).fetchone()
  conn.close()

  return {
    "ok": True,
    "subscription": {
      "id": row[0],
      "email": row[1],
      "plan": row[2],
      "billing_cycle": row[3],
      "status": row[4],
      "canceled_at": row[5],
      "cancel_reason": row[6],
    }
  }


@app.get("/subscriptions/{subscription_id}/timeline")
def subscription_timeline(subscription_id: int, owner_session: str = Header(default="", alias="x-owner-session")):
  require_owner_session((owner_session or "").strip())
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  sub = conn.execute(
    '''
    SELECT id, email, plan, billing_cycle, status, trial_days, trial_ends_at,
           created_at, canceled_at, cancel_reason, next_renewal_at
    FROM subscriptions
    WHERE id = ?
    ''',
    (subscription_id,)
  ).fetchone()
  if not sub:
    conn.close()
    raise HTTPException(status_code=404, detail="Subscription not found.")

  invoices = conn.execute(
    '''
    SELECT id, amount_usd, currency, status, invoice_type, due_at, paid_at,
           period_start, period_end, provider_invoice_id, created_at
    FROM invoices
    WHERE subscription_id = ?
    ORDER BY id DESC
    LIMIT 40
    ''',
    (subscription_id,)
  ).fetchall()

  pay_events = conn.execute(
    '''
    SELECT id, event_type, payload_json, created_at
    FROM payment_events
    WHERE subscription_id = ?
    ORDER BY id DESC
    LIMIT 60
    ''',
    (subscription_id,)
  ).fetchall()
  conn.close()

  timeline = [
    {
      "timestamp": sub["created_at"],
      "title": "Subscription created",
      "detail": f"{sub['email']} on {str(sub['plan']).upper()} ({sub['billing_cycle']})",
      "source": "subscription",
    }
  ]

  if sub["trial_days"] and sub["trial_days"] > 0:
    timeline.append({
      "timestamp": sub["created_at"],
      "title": "Trial enabled",
      "detail": f"{sub['trial_days']} days",
      "source": "subscription",
    })

  if sub["trial_ends_at"]:
    timeline.append({
      "timestamp": sub["trial_ends_at"],
      "title": "Trial ends",
      "detail": "Trial period expiration",
      "source": "subscription",
    })

  if sub["next_renewal_at"]:
    timeline.append({
      "timestamp": sub["next_renewal_at"],
      "title": "Next renewal",
      "detail": "Scheduled renewal window",
      "source": "subscription",
    })

  if sub["canceled_at"]:
    timeline.append({
      "timestamp": sub["canceled_at"],
      "title": "Subscription canceled",
      "detail": sub["cancel_reason"] or "Canceled",
      "source": "subscription",
    })

  for inv in invoices:
    label = f"Invoice {inv['status']}"
    detail = f"{inv['invoice_type']} ${inv['amount_usd']} {inv['currency']}"
    timeline.append({
      "timestamp": inv["paid_at"] or inv["due_at"] or inv["created_at"],
      "title": label,
      "detail": detail,
      "source": "invoice",
      "invoice_id": inv["id"],
    })

  for evt in pay_events:
    timeline.append({
      "timestamp": evt["created_at"],
      "title": f"Payment event: {evt['event_type']}",
      "detail": "Recorded from payment pipeline",
      "source": "payment_event",
      "event_id": evt["id"],
    })

  timeline.sort(key=lambda item: item.get("timestamp") or "", reverse=True)

  return {
    "subscription": {
      "id": sub["id"],
      "email": sub["email"],
      "plan": sub["plan"],
      "billing_cycle": sub["billing_cycle"],
      "status": sub["status"],
    },
    "timeline": timeline[:80],
  }


@app.get("/subscriptions/admin/export.csv")
def subscriptions_admin_export(owner_session_query: str = "", owner_session: str = Header(default="", alias="x-owner-session")):
  token = (owner_session or "").strip() or (owner_session_query or "").strip()
  require_owner_session(token)
  conn = sqlite3.connect(DB_PATH)
  conn.row_factory = sqlite3.Row
  rows = conn.execute(
    '''
        SELECT id, email, plan, billing_cycle, amount_usd, coupon_code, discount_percent,
          trial_days, trial_ends_at, status, canceled_at, cancel_reason,
          payment_provider, provider_session_id, next_renewal_at, created_at
    FROM subscriptions
    ORDER BY id DESC
    '''
  ).fetchall()
  conn.close()

  output = io.StringIO()
  writer = csv.writer(output)
  writer.writerow([
    "id",
    "email",
    "plan",
    "billing_cycle",
    "amount_usd",
    "coupon_code",
    "discount_percent",
    "trial_days",
    "trial_ends_at",
    "status",
    "canceled_at",
    "cancel_reason",
    "payment_provider",
    "provider_session_id",
    "next_renewal_at",
    "created_at",
  ])
  for row in rows:
    writer.writerow([
      row["id"],
      row["email"],
      row["plan"],
      row["billing_cycle"],
      row["amount_usd"],
      row["coupon_code"] or "",
      row["discount_percent"],
      row["trial_days"],
      row["trial_ends_at"] or "",
      row["status"],
      row["canceled_at"] or "",
      row["cancel_reason"] or "",
      row["payment_provider"] or "",
      row["provider_session_id"] or "",
      row["next_renewal_at"] or "",
      row["created_at"],
    ])

  return Response(
    content=output.getvalue(),
    media_type="text/csv",
    headers={"Content-Disposition": "attachment; filename=subscriptions_export.csv"},
  )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
  speaker = normalize_dialogue_role(req.speaker, "me")
  audience = normalize_dialogue_role(req.audience, "me")
  dialogue_message = build_dialogue_message(req.message, speaker, audience)
  result = bot.process_user_input(dialogue_message)
  saved_message = f"[{speaker} -> {audience}] {req.message}"
  save_interaction(req.user_id, saved_message, result)
  return ChatResponse(
    message=result["message"],
    emotional_context=result["emotional_context"],
    intellectual_analysis=result["intellectual_analysis"],
    saved=True,
    dialogue_context={
      "speaker": speaker,
      "audience": audience,
    }
  )


@app.post("/reset")
def reset():
    return {"message": bot.reset_conversation()}


@app.get("/history/{user_id}")
def history(user_id: str):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        '''
        SELECT user_message, bot_response, emotional_context, intellectual_analysis, created_at
        FROM conversations
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 50
        ''',
        (user_id,)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


@app.post("/ai-human/session")
def ai_human_session(_: AIHumanSessionRequest):
    visual_url = AI_HUMAN_LOOP_URL or AI_HUMAN_STREAM_URL
    if visual_url:
        return {
            "enabled": True,
            "mode": "stream",
            "provider": AI_HUMAN_PROVIDER,
            "persona": AI_HUMAN_PERSONA,
            "stream_url": visual_url,
            "mode1_visual_loop": True,
            "mode2_voice_sync": True,
        }

    return {
        "enabled": False,
        "mode": "voice_only",
        "provider": "browser_speech",
        "persona": AI_HUMAN_PERSONA,
        "mode1_visual_loop": False,
        "mode2_voice_sync": True,
        "message": "Set AI_HUMAN_LOOP_URL or AI_HUMAN_STREAM_URL to enable visual loop mode.",
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return '''
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Amara Live</title>
  <meta name="theme-color" content="#061525" />
  <meta name="application-name" content="Amara Live" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-title" content="Amara" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <link rel="manifest" href="/manifest.webmanifest" />
  <link rel="apple-touch-icon" href="/assets/amara-portrait-v2.png" />
  <style>
    @import url("https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Sora:wght@500;600;700&family=JetBrains+Mono:wght@400;600&display=swap");

    :root {
      --bg: #02070f;
      --bg-2: #0a1a2c;
      --panel: rgba(10, 21, 39, 0.84);
      --panel-strong: rgba(9, 27, 47, 0.95);
      --line: rgba(88, 180, 235, 0.24);
      --line-strong: rgba(74, 214, 238, 0.44);
      --text: #f1f8ff;
      --muted: #90a9c7;
      --accent: #52c9f2;
      --accent-2: #4ad6ee;
      --accent-3: #ffc56c;
      --shadow: 0 30px 90px rgba(0, 0, 0, 0.5);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      color: var(--text);
      font-family: "Plus Jakarta Sans", "Segoe UI", sans-serif;
      background:
        radial-gradient(1200px 740px at 12% -8%, rgba(82, 201, 242, 0.26), transparent 52%),
        radial-gradient(980px 620px at 108% 8%, rgba(74, 214, 238, 0.17), transparent 54%),
        radial-gradient(900px 540px at 48% 112%, rgba(255, 197, 108, 0.1), transparent 62%),
        linear-gradient(150deg, #02070f 0%, #091726 48%, #0c243a 100%);
      background-attachment: fixed;
      min-height: 100vh;
      overflow-x: hidden;
    }

    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image:
        linear-gradient(rgba(136, 210, 255, 0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(136, 210, 255, 0.045) 1px, transparent 1px);
      background-size: 42px 42px;
      background-position: 0 0, 0 0;
      mask-image: linear-gradient(180deg, rgba(0, 0, 0, 0.7), transparent 85%);
      opacity: 0.32;
      animation: grid-drift 20s linear infinite;
    }

    body::after {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background:
        radial-gradient(circle at 50% -14%, rgba(84, 244, 197, 0.08), transparent 46%),
        linear-gradient(180deg, rgba(84, 244, 197, 0.03), rgba(84, 244, 197, 0));
      opacity: 0.62;
      mix-blend-mode: screen;
    }

    .ambient-orb {
      position: fixed;
      border-radius: 50%;
      pointer-events: none;
      z-index: 0;
      filter: blur(8px);
    }

    .ambient-orb.orb-a {
      width: 420px;
      height: 420px;
      top: -150px;
      left: -120px;
      background: radial-gradient(circle, rgba(82, 201, 242, 0.24), rgba(82, 201, 242, 0));
      animation: orb-float-a 15s ease-in-out infinite;
    }

    .ambient-orb.orb-b {
      width: 360px;
      height: 360px;
      right: -90px;
      top: 14%;
      background: radial-gradient(circle, rgba(74, 214, 238, 0.18), rgba(74, 214, 238, 0));
      animation: orb-float-b 18s ease-in-out infinite;
    }

    .ambient-beam {
      position: fixed;
      left: -30vw;
      top: -5vh;
      width: 46vw;
      height: 130vh;
      pointer-events: none;
      z-index: 0;
      background: linear-gradient(100deg, rgba(82, 201, 242, 0), rgba(82, 201, 242, 0.09), rgba(82, 201, 242, 0));
      transform: rotate(8deg);
      opacity: 0.22;
      animation: beam-scan 13s linear infinite;
    }

    @keyframes grid-drift {
      0% { background-position: 0 0, 0 0; }
      100% { background-position: 42px 42px, 42px 42px; }
    }

    @keyframes orb-float-a {
      0%, 100% { transform: translate(0, 0) scale(1); }
      50% { transform: translate(40px, 24px) scale(1.08); }
    }

    @keyframes orb-float-b {
      0%, 100% { transform: translate(0, 0) scale(1); }
      50% { transform: translate(-34px, -26px) scale(1.06); }
    }

    @keyframes beam-scan {
      0% { transform: translateX(-22vw) rotate(8deg); opacity: 0.12; }
      45% { opacity: 0.26; }
      100% { transform: translateX(140vw) rotate(8deg); opacity: 0.1; }
    }

    .wrap {
      width: min(1200px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 28px 0 36px;
      position: relative;
      z-index: 1;
    }

    .hero {
      display: grid;
      grid-template-columns: 1.4fr 0.9fr;
      gap: 18px;
      align-items: stretch;
      margin-bottom: 18px;
    }

    .brand, .status-card, .card {
      background: var(--panel);
      border: 1px solid var(--line);
      box-shadow: var(--shadow);
      backdrop-filter: blur(20px);
    }

    .brand {
      border-radius: 24px;
      padding: 28px;
      position: relative;
      overflow: hidden;
      background:
        linear-gradient(160deg, rgba(8, 24, 44, 0.95), rgba(7, 18, 33, 0.86)),
        var(--panel);
    }

    .brand::before {
      content: "";
      position: absolute;
      inset: 0;
      background: linear-gradient(110deg, rgba(84, 244, 197, 0) 35%, rgba(84, 244, 197, 0.08) 50%, rgba(84, 244, 197, 0) 65%);
      transform: translateX(-120%);
      animation: panel-sweep 7.5s linear infinite;
      pointer-events: none;
    }

    .brand::after {
      content: "";
      position: absolute;
      inset: auto -18% -40% auto;
      width: 320px;
      height: 320px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(125, 211, 252, 0.22), transparent 68%);
      pointer-events: none;
    }

    .eyebrow {
      display: inline-flex;
      gap: 8px;
      align-items: center;
      padding: 7px 12px;
      border-radius: 8px;
      border: 1px solid var(--line-strong);
      background: rgba(8, 20, 36, 0.82);
      color: var(--accent);
      font-size: 12px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      margin-bottom: 18px;
      font-family: "JetBrains Mono", monospace;
    }

    .tech-ribbon {
      margin-top: 16px;
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
    }

    .tech-ribbon span {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border: 1px solid rgba(84, 244, 197, 0.28);
      background: rgba(8, 24, 40, 0.68);
      border-radius: 8px;
      padding: 6px 8px;
      color: #9cf3d8;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-family: "JetBrains Mono", monospace;
    }

    h1 {
      margin: 0 0 12px;
      font-family: "Sora", "Plus Jakarta Sans", sans-serif;
      font-size: clamp(34px, 5vw, 58px);
      line-height: 0.96;
      letter-spacing: -0.04em;
    }

    .lead {
      margin: 0;
      color: var(--muted);
      font-size: 16px;
      line-height: 1.7;
      max-width: 62ch;
    }

    .stats {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 22px;
    }

    .stat {
      border-radius: 18px;
      padding: 14px;
      background: rgba(7, 14, 25, 0.5);
      border: 1px solid rgba(141, 177, 231, 0.14);
    }

    .stat .label {
      display: block;
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 8px;
    }

    .stat .value {
      font-size: 15px;
      font-weight: 700;
      color: var(--text);
    }

    .status-card {
      border-radius: 28px;
      padding: 24px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 16px;
      position: relative;
      overflow: hidden;
      background:
        radial-gradient(circle at 18% 4%, rgba(125, 211, 252, 0.14), transparent 38%),
        linear-gradient(170deg, rgba(15, 30, 49, 0.92), rgba(11, 22, 38, 0.88));
    }

    .status-card::after {
      content: "";
      position: absolute;
      inset: auto auto -36% -28%;
      width: 240px;
      height: 240px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(255, 203, 111, 0.24), rgba(255, 203, 111, 0));
      pointer-events: none;
    }

    .status-shell {
      display: grid;
      grid-template-columns: 156px 1fr;
      gap: 16px;
      align-items: start;
      position: relative;
      z-index: 1;
    }

    .human-stage {
      --emotion-color: #74d7f7;
      --emotion-glow: rgba(63, 207, 232, 0.32);
      --emotion-soft: rgba(88, 203, 232, 0.12);
      position: relative;
      width: 156px;
      height: 244px;
      border-radius: 26px;
      background: linear-gradient(180deg, rgba(27, 35, 48, 0.88), rgba(13, 20, 30, 0.96));
      border: 1px solid rgba(180, 195, 219, 0.26);
      padding: 10px;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 16px 28px rgba(0, 0, 0, 0.26);
      overflow: hidden;
    }

    .human-stage::before {
      content: "";
      position: absolute;
      inset: -8px;
      border-radius: 32px;
      border: 1px solid rgba(189, 205, 228, 0.18);
      pointer-events: none;
    }

    .human-stage::after {
      content: "";
      position: absolute;
      left: 10px;
      right: 10px;
      bottom: -7px;
      height: 9px;
      border-radius: 999px;
      background: radial-gradient(circle, rgba(0, 0, 0, 0.38), rgba(0, 0, 0, 0));
      filter: blur(2.5px);
      pointer-events: none;
    }

    .human-stage.speaking {
      border-color: color-mix(in srgb, var(--emotion-color) 72%, white);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 0 0 1px var(--emotion-glow), 0 12px 32px rgba(0, 0, 0, 0.32);
    }

    .human-stage.speaking::before {
      border-color: rgba(255, 216, 148, 0.26);
    }

    .human-video {
      position: absolute;
      inset: 10px;
      z-index: 5;
      opacity: 0;
      width: calc(100% - 20px);
      height: calc(100% - 20px);
      border-radius: 16px;
      object-fit: cover;
      background: #0d1622;
      border: 1px solid rgba(197, 212, 236, 0.16);
      transition: opacity 420ms ease;
    }

    .human-stage.streaming .human-video { opacity: 1; }
    .human-stage.streaming .amara-presence { opacity: 0; transform: scale(0.98); }

    .human-placeholder {
      position: absolute;
      inset: 10px;
      border-radius: 16px;
      display: grid;
      place-items: center;
      text-align: center;
      padding: 14px;
      background: linear-gradient(180deg, rgba(40, 53, 74, 0.9), rgba(24, 35, 51, 0.95));
      color: #c9d9ee;
      font-size: 12px;
      line-height: 1.5;
      border: 1px solid rgba(197, 212, 236, 0.16);
    }

    .human-placeholder .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #ffd699;
      box-shadow: 0 0 0 8px rgba(255, 214, 153, 0.14);
      margin: 0 auto 10px;
      animation: feed-pulse 2.2s ease-in-out infinite;
    }

    .human-overlay {
      position: absolute;
      inset: 10px;
      border-radius: 16px;
      background:
        radial-gradient(circle at 22% 10%, rgba(255, 255, 255, 0.08), transparent 36%),
        linear-gradient(180deg, rgba(255, 255, 255, 0.05), rgba(0, 0, 0, 0));
      pointer-events: none;
      z-index: 6;
    }

    .amara-presence {
      position: absolute;
      inset: 10px;
      overflow: hidden;
      border-radius: 16px;
      background: #07111f;
      border: 1px solid rgba(197, 212, 236, 0.16);
      isolation: isolate;
      opacity: 1;
      transform: scale(1);
      transition: opacity 420ms ease, transform 420ms ease;
    }

    .amara-presence::before {
      content: "";
      position: absolute;
      inset: -30%;
      z-index: 0;
      background: conic-gradient(from 180deg, transparent, var(--emotion-glow), transparent 30%, var(--emotion-soft), transparent 66%);
      animation: emotion-orbit 10s linear infinite;
    }

    .amara-presence::after {
      content: "";
      position: absolute;
      inset: 0;
      z-index: 3;
      pointer-events: none;
      background:
        radial-gradient(circle at 50% 30%, transparent 24%, rgba(2, 8, 17, 0.08) 64%, rgba(2, 8, 17, 0.5) 100%),
        linear-gradient(180deg, rgba(255, 255, 255, 0.03), transparent 30%, rgba(2, 8, 17, 0.18));
    }

    .emotion-aura {
      position: absolute;
      inset: 6% 5% 24%;
      z-index: 1;
      border-radius: 50%;
      background: radial-gradient(circle, var(--emotion-glow), transparent 68%);
      filter: blur(10px);
      opacity: calc(0.46 + (var(--emotion-level, 0.5) * 0.4));
      animation: emotion-aura 4.8s ease-in-out infinite;
      transition: background 550ms ease;
    }

    .portrait-motion {
      position: absolute;
      inset: 0;
      z-index: 2;
      transform-origin: 50% 78%;
      animation: emotion-neutral 7s ease-in-out infinite;
    }

    .amara-portrait {
      width: 100%;
      height: 100%;
      display: block;
      object-fit: cover;
      object-position: 50% 40%;
      transform: scale(1.035);
      filter: brightness(1) saturate(1) contrast(1.02);
      transition: filter 700ms ease, transform 700ms cubic-bezier(.2,.8,.2,1);
      animation: portrait-breathe 5.8s ease-in-out infinite;
    }

    .photo-blink {
      position: absolute;
      top: 25.1%;
      z-index: 4;
      width: 12%;
      height: 1.8%;
      border-radius: 999px;
      background: rgba(67, 36, 28, 0.82);
      box-shadow: 0 1px 0 rgba(17, 8, 7, 0.5);
      opacity: 0;
      transform: scaleY(0.15);
      animation: portrait-blink 6.8s linear infinite;
      pointer-events: none;
    }

    .photo-blink.left { left: 34%; }
    .photo-blink.right { right: 32%; animation-delay: 24ms; }

    .emotion-chip {
      position: absolute;
      top: 8px;
      left: 8px;
      z-index: 7;
      min-width: 74px;
      padding: 5px 7px 6px;
      border: 1px solid color-mix(in srgb, var(--emotion-color) 48%, transparent);
      border-radius: 10px;
      background: rgba(4, 10, 20, 0.72);
      box-shadow: 0 8px 20px rgba(0, 0, 0, 0.22);
      backdrop-filter: blur(9px);
      color: #f4f8ff;
      font-size: 9px;
      font-weight: 800;
      letter-spacing: 0.09em;
      text-transform: uppercase;
    }

    .emotion-meter {
      display: block;
      width: 100%;
      height: 2px;
      margin-top: 5px;
      overflow: hidden;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.14);
    }

    .emotion-meter > span {
      display: block;
      width: calc(var(--emotion-level, 0.5) * 100%);
      height: 100%;
      border-radius: inherit;
      background: var(--emotion-color);
      box-shadow: 0 0 8px var(--emotion-color);
      transition: width 700ms ease, background 500ms ease;
    }

    .speech-wave {
      position: absolute;
      right: 8px;
      bottom: 34px;
      z-index: 7;
      height: 22px;
      display: flex;
      align-items: center;
      gap: 2px;
      padding: 4px 6px;
      border-radius: 999px;
      background: rgba(4, 10, 20, 0.64);
      border: 1px solid rgba(255, 255, 255, 0.1);
      opacity: 0;
      transform: translateY(4px);
      transition: opacity 240ms ease, transform 240ms ease;
    }

    .speech-wave span {
      width: 2px;
      height: 5px;
      border-radius: 99px;
      background: var(--emotion-color);
      box-shadow: 0 0 6px var(--emotion-color);
    }

    .human-stage.speaking .speech-wave { opacity: 1; transform: translateY(0); }
    .human-stage.speaking .speech-wave span { animation: speech-bar 520ms ease-in-out infinite alternate; }
    .human-stage.speaking .speech-wave span:nth-child(2) { animation-delay: -180ms; }
    .human-stage.speaking .speech-wave span:nth-child(3) { animation-delay: -360ms; }
    .human-stage.speaking .speech-wave span:nth-child(4) { animation-delay: -100ms; }
    .human-stage.speaking .speech-wave span:nth-child(5) { animation-delay: -280ms; }
    .human-stage.speaking .amara-portrait { animation: portrait-speaking 900ms ease-in-out infinite; }

    .human-stage.thinking .portrait-motion { animation: emotion-thinking 2.4s ease-in-out infinite; }
    .human-stage.thinking .emotion-chip { box-shadow: 0 0 18px var(--emotion-glow); }

    .amara-presence[data-emotion="joy"] { --emotion-color: #ffd36a; --emotion-glow: rgba(255, 196, 76, 0.42); --emotion-soft: rgba(255, 192, 69, 0.16); }
    .amara-presence[data-emotion="joy"] .portrait-motion { animation-name: emotion-joy; animation-duration: 4.4s; }
    .amara-presence[data-emotion="joy"] .amara-portrait { filter: brightness(1.08) saturate(1.08) contrast(1.02); }

    .amara-presence[data-emotion="calm"] { --emotion-color: #70e0c1; --emotion-glow: rgba(81, 224, 188, 0.34); --emotion-soft: rgba(81, 224, 188, 0.12); }
    .amara-presence[data-emotion="calm"] .portrait-motion { animation-name: emotion-calm; animation-duration: 8s; }

    .amara-presence[data-emotion="sadness"] { --emotion-color: #88a9ff; --emotion-glow: rgba(92, 125, 222, 0.38); --emotion-soft: rgba(92, 125, 222, 0.14); }
    .amara-presence[data-emotion="sadness"] .portrait-motion { animation-name: emotion-sadness; animation-duration: 7s; }
    .amara-presence[data-emotion="sadness"] .amara-portrait { filter: brightness(0.9) saturate(0.78) contrast(1.02); }

    .amara-presence[data-emotion="anger"] { --emotion-color: #ff8c78; --emotion-glow: rgba(255, 103, 82, 0.4); --emotion-soft: rgba(255, 103, 82, 0.14); }
    .amara-presence[data-emotion="anger"] .portrait-motion { animation-name: emotion-focus; animation-duration: 3s; }
    .amara-presence[data-emotion="anger"] .amara-portrait { filter: brightness(0.98) saturate(1.1) contrast(1.1); }

    .amara-presence[data-emotion="curious"] { --emotion-color: #c3a2ff; --emotion-glow: rgba(151, 112, 255, 0.4); --emotion-soft: rgba(151, 112, 255, 0.14); }
    .amara-presence[data-emotion="curious"] .portrait-motion { animation-name: emotion-curious; animation-duration: 5.2s; }

    .amara-presence[data-emotion="confused"] { --emotion-color: #ffc27a; --emotion-glow: rgba(238, 154, 71, 0.38); --emotion-soft: rgba(238, 154, 71, 0.14); }
    .amara-presence[data-emotion="confused"] .portrait-motion { animation-name: emotion-confused; animation-duration: 4s; }

    .amara-presence[data-emotion="confident"] { --emotion-color: #69e5ff; --emotion-glow: rgba(50, 202, 245, 0.42); --emotion-soft: rgba(50, 202, 245, 0.14); }
    .amara-presence[data-emotion="confident"] .portrait-motion { animation-name: emotion-confident; animation-duration: 6s; }

    @keyframes portrait-breathe {
      0%, 100% { transform: scale(1.035); }
      50% { transform: scale(1.052) translateY(-0.4%); }
    }

    @keyframes portrait-speaking {
      0%, 100% { transform: scale(1.045) translateY(0); }
      50% { transform: scale(1.058) translateY(-0.7%); }
    }

    @keyframes portrait-blink {
      0%, 46%, 48%, 78%, 80%, 100% { opacity: 0; transform: scaleY(0.1); }
      47%, 79% { opacity: 0.92; transform: scaleY(1); }
    }

    @keyframes emotion-orbit { to { transform: rotate(360deg); } }
    @keyframes emotion-aura { 0%, 100% { transform: scale(0.94); opacity: 0.48; } 50% { transform: scale(1.08); opacity: 0.82; } }
    @keyframes emotion-neutral { 0%, 100% { transform: translateY(0) rotate(0); } 50% { transform: translateY(-1.1%) rotate(0.25deg); } }
    @keyframes emotion-calm { 0%, 100% { transform: translateY(0) scale(1); } 50% { transform: translateY(-0.8%) scale(1.006); } }
    @keyframes emotion-joy { 0%, 100% { transform: translateY(0) rotate(0); } 45% { transform: translateY(-1.8%) rotate(-0.45deg); } 70% { transform: translateY(-0.7%) rotate(0.35deg); } }
    @keyframes emotion-sadness { 0%, 100% { transform: translateY(0) rotate(0); } 50% { transform: translateY(1.2%) rotate(0.55deg) scale(0.995); } }
    @keyframes emotion-focus { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.014); } }
    @keyframes emotion-curious { 0%, 100% { transform: rotate(0) translateY(0); } 45% { transform: rotate(-1.25deg) translateY(-0.8%); } 70% { transform: rotate(0.6deg) translateY(-0.3%); } }
    @keyframes emotion-confused { 0%, 100% { transform: rotate(0); } 35% { transform: rotate(-0.8deg); } 70% { transform: rotate(0.8deg); } }
    @keyframes emotion-confident { 0%, 100% { transform: scale(1) translateY(0); } 50% { transform: scale(1.01) translateY(-0.7%); } }
    @keyframes emotion-thinking { 0%, 100% { transform: scale(1) rotate(0); } 50% { transform: scale(1.018) rotate(-0.7deg); } }
    @keyframes speech-bar { from { height: 4px; } to { height: 14px; } }

    .human-stage .avatar-badge {
      position: absolute;
      bottom: 10px;
      left: 50%;
      transform: translateX(-50%);
      padding: 3px 7px;
      border-radius: 999px;
      border: 1px solid rgba(255, 234, 185, 0.42);
      background: rgba(26, 19, 12, 0.74);
      color: #ffe7b6;
      font-size: 10px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      font-weight: 700;
      text-shadow: 0 0 6px rgba(255, 223, 157, 0.34);
      z-index: 3;
    }

    .human-actions {
      margin-top: 10px;
      display: grid;
      gap: 8px;
    }

    .human-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }

    .human-btn {
      width: 100%;
      border: 1px solid rgba(141, 177, 231, 0.28);
      background: rgba(13, 22, 34, 0.74);
      color: var(--text);
      padding: 8px 10px;
      border-radius: 10px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
    }

    .human-btn:hover {
      border-color: rgba(125, 211, 252, 0.5);
      background: rgba(14, 27, 43, 0.88);
    }

    .human-btn:disabled {
      cursor: not-allowed;
      opacity: 0.7;
    }

    .human-select {
      width: 100%;
      border: 1px solid rgba(141, 177, 231, 0.28);
      background: rgba(13, 22, 34, 0.74);
      color: var(--text);
      padding: 8px 10px;
      border-radius: 10px;
      font-size: 12px;
      font-weight: 600;
    }

    .human-toggle {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
    }

    .voice-meta {
      margin-top: 2px;
      color: var(--muted);
      font-size: 11px;
      letter-spacing: 0.01em;
    }

    .provider-controls {
      margin-top: 10px;
      display: grid;
      gap: 8px;
    }

    .provider-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      align-items: center;
    }

    .avatar {
      position: relative;
      width: 100%;
      height: 100%;
      border-radius: 16px;
      background: linear-gradient(180deg, rgba(39, 54, 76, 0.98), rgba(22, 31, 45, 0.98));
      overflow: hidden;
      animation: avatar-breathe 4.6s ease-in-out infinite;
      transform-origin: 50% 100%;
    }

    .avatar::before {
      content: "";
      position: absolute;
      inset: 0;
      background:
        radial-gradient(circle at 28% 12%, rgba(255, 255, 255, 0.14), transparent 42%),
        linear-gradient(180deg, rgba(255, 255, 255, 0.06), rgba(0, 0, 0, 0));
      opacity: 0.82;
      pointer-events: none;
      animation: skin-light-shift 6.2s ease-in-out infinite;
    }

    .avatar::after {
      content: "";
      position: absolute;
      left: 12px;
      right: 12px;
      top: 14px;
      bottom: 22px;
      border-radius: 16px;
      border: 1px solid rgba(197, 212, 236, 0.16);
      box-shadow: inset 0 0 16px rgba(0, 0, 0, 0.16);
      pointer-events: none;
    }

    .avatar-floor {
      position: absolute;
      left: 14px;
      right: 14px;
      bottom: 8px;
      height: 16px;
      border-radius: 999px;
      background: radial-gradient(circle, rgba(0, 0, 0, 0.42), rgba(0, 0, 0, 0));
      filter: blur(2px);
    }

    .avatar-halo {
      position: absolute;
      top: 8px;
      left: 50%;
      transform: translateX(-50%);
      width: 66px;
      height: 66px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(255, 221, 166, 0.24), rgba(255, 221, 166, 0));
      animation: halo-pulse 5.2s ease-in-out infinite;
    }

    .avatar-hair {
      position: absolute;
      top: 18px;
      left: 50%;
      transform: translateX(-50%);
      width: 54px;
      height: 36px;
      border-radius: 28px 28px 16px 16px;
      background:
        radial-gradient(circle at 30% 26%, rgba(82, 66, 58, 0.34), rgba(0, 0, 0, 0) 34%),
        radial-gradient(circle at 58% 32%, #2e2221, #131113 68%);
      box-shadow: inset -2px -2px 0 rgba(0, 0, 0, 0.24), inset 2px 2px 0 rgba(255, 255, 255, 0.03);
    }

    .avatar-face {
      position: absolute;
      top: 36px;
      left: 50%;
      transform: translateX(-50%);
      width: 42px;
      height: 46px;
      border-radius: 16px 16px 18px 18px;
      background: linear-gradient(180deg, #8c5a43, #5c392b 64%, #4f3125);
      box-shadow: inset -3px -2px 0 rgba(0, 0, 0, 0.2), inset 2px 2px 0 rgba(255, 255, 255, 0.08);
    }

    .avatar-face::before,
    .avatar-face::after {
      content: "";
      position: absolute;
      top: 18px;
      width: 6px;
      height: 10px;
      border-radius: 50%;
      background: linear-gradient(180deg, #7a4b38, #5e382a);
    }

    .avatar-face::before {
      left: -4px;
    }

    .avatar-face::after {
      right: -4px;
    }

    .avatar-eye {
      position: absolute;
      top: 16px;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #1a1d26;
      box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.16);
      transform-origin: 50% 50%;
      animation: avatar-blink 6.4s infinite;
    }

    .avatar-eye.left { left: 10px; }
    .avatar-eye.right { right: 10px; }

    .avatar-nose {
      position: absolute;
      top: 24px;
      left: 50%;
      transform: translateX(-50%);
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: rgba(89, 54, 41, 0.78);
    }

    .avatar-smile {
      position: absolute;
      bottom: 9px;
      left: 50%;
      transform: translateX(-50%);
      width: 14px;
      height: 8px;
      border-bottom: 2px solid #44231b;
      border-radius: 0 0 10px 10px;
    }

    .avatar-wrap.speaking .avatar {
      animation: avatar-speak-breathe 1.45s ease-in-out infinite;
    }

    .avatar-wrap.speaking .avatar-halo {
      animation: halo-speak 1.2s ease-in-out infinite;
    }

    .avatar-wrap.speaking .avatar-smile {
      animation: avatar-talk 320ms ease-in-out infinite;
    }

    .avatar-neck {
      position: absolute;
      top: 84px;
      left: 50%;
      transform: translateX(-50%);
      width: 12px;
      height: 10px;
      border-radius: 0 0 6px 6px;
      background: #6f4333;
    }

    .avatar-torso {
      position: absolute;
      top: 94px;
      left: 50%;
      transform: translateX(-50%);
      width: 70px;
      height: 72px;
      border-radius: 24px 24px 18px 18px;
      background: linear-gradient(180deg, #2f4464, #243753 64%, #1d2c42);
      box-shadow: inset -6px -6px 0 rgba(0, 0, 0, 0.18), inset 4px 4px 0 rgba(255, 255, 255, 0.08);
    }

    .avatar-arm {
      position: absolute;
      top: 102px;
      width: 16px;
      height: 70px;
      border-radius: 14px;
      background: linear-gradient(180deg, #334c71, #243a5a);
    }

    .avatar-arm.left {
      left: 20px;
      transform: rotate(8deg);
    }

    .avatar-arm.right {
      right: 20px;
      transform: rotate(-8deg);
    }

    .avatar-hand {
      position: absolute;
      left: 50%;
      transform: translateX(-50%);
      bottom: -5px;
      width: 14px;
      height: 12px;
      border-radius: 50%;
      background: #5e382a;
    }

    .avatar-hip {
      position: absolute;
      top: 166px;
      left: 50%;
      transform: translateX(-50%);
      width: 56px;
      height: 18px;
      border-radius: 12px;
      background: linear-gradient(180deg, #202f46, #172538);
    }

    .avatar-leg {
      position: absolute;
      top: 182px;
      width: 20px;
      height: 32px;
      border-radius: 10px;
      background: linear-gradient(180deg, #2a3e5d, #1c2f49);
    }

    .avatar-leg.left {
      left: 43px;
    }

    .avatar-leg.right {
      right: 43px;
    }

    .avatar-shoe {
      position: absolute;
      left: 50%;
      transform: translateX(-50%);
      bottom: -5px;
      width: 22px;
      height: 10px;
      border-radius: 8px;
      background: #121722;
    }

    .avatar-badge {
      position: absolute;
      bottom: 10px;
      left: 50%;
      transform: translateX(-50%);
      padding: 3px 7px;
      border-radius: 999px;
      border: 1px solid rgba(255, 234, 185, 0.42);
      background: rgba(26, 19, 12, 0.74);
      color: #ffe7b6;
      font-size: 10px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      font-weight: 700;
      text-shadow: 0 0 6px rgba(255, 223, 157, 0.34);
    }

    @keyframes avatar-breathe {
      0%, 100% { transform: scale(1); }
      50% { transform: scale(1.02); }
    }

    @keyframes halo-pulse {
      0%, 100% { opacity: 0.72; transform: translateX(-50%) scale(1); }
      50% { opacity: 1; transform: translateX(-50%) scale(1.08); }
    }

    @keyframes halo-speak {
      0%, 100% { opacity: 0.76; transform: translateX(-50%) scale(1); }
      50% { opacity: 1; transform: translateX(-50%) scale(1.16); }
    }

    @keyframes avatar-blink {
      0%, 47%, 49%, 100% { transform: scaleY(1); }
      48% { transform: scaleY(0.08); }
    }

    @keyframes avatar-speak-breathe {
      0%, 100% { transform: scale(1); }
      50% { transform: scale(1.03); }
    }

    @keyframes avatar-talk {
      0%, 100% {
        width: 14px;
        height: 8px;
        border-bottom-width: 2px;
      }
      50% {
        width: 12px;
        height: 4px;
        border-bottom-width: 1px;
      }
    }

    @keyframes skin-light-shift {
      0% {
        opacity: 0.78;
      }
      50% {
        opacity: 0.92;
      }
      100% {
        opacity: 0.78;
      }
    }

    @keyframes feed-pulse {
      0%, 100% { transform: scale(1); opacity: 0.8; }
      50% { transform: scale(1.1); opacity: 1; }
    }

    @keyframes panel-sweep {
      0% { transform: translateX(-120%); }
      100% { transform: translateX(120%); }
    }

    @keyframes spark-shift {
      0%, 100% { opacity: 0.7; transform: scaleY(0.7); }
      50% { opacity: 1; transform: scaleY(1.1); }
    }

    @keyframes dot-pulse {
      0% { box-shadow: 0 0 0 0 rgba(84, 244, 197, 0.36); }
      100% { box-shadow: 0 0 0 8px rgba(84, 244, 197, 0); }
    }

    .status-pill {
      display: inline-flex;
      width: fit-content;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border-radius: 999px;
      background: rgba(86, 242, 193, 0.12);
      color: var(--accent-2);
      border: 1px solid rgba(86, 242, 193, 0.22);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .status-pill.warn {
      background: rgba(255, 203, 111, 0.14);
      color: #ffd699;
      border-color: rgba(255, 203, 111, 0.3);
    }

    .status-pill.bad {
      background: rgba(255, 132, 132, 0.14);
      color: #ffb8b8;
      border-color: rgba(255, 132, 132, 0.3);
    }

    .status-note {
      margin: 0;
      color: var(--muted);
      line-height: 1.65;
    }

    .status-soft {
      display: inline-flex;
      margin-top: 10px;
      padding: 5px 10px;
      border-radius: 999px;
      background: rgba(255, 203, 111, 0.13);
      border: 1px solid rgba(255, 203, 111, 0.22);
      color: #ffd699;
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      width: fit-content;
      font-weight: 700;
    }

    .metric-deck {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-top: 14px;
      margin-bottom: 14px;
    }

    .metric-card {
      border-radius: 12px;
      padding: 10px;
      background: rgba(9, 22, 38, 0.74);
      border: 1px solid rgba(92, 185, 255, 0.24);
    }

    .metric-name {
      display: block;
      color: var(--muted);
      font-size: 10px;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      margin-bottom: 8px;
      font-family: "JetBrains Mono", monospace;
    }

    .metric-value {
      font-size: 14px;
      font-weight: 700;
      color: var(--text);
      margin-bottom: 8px;
    }

    .spark {
      height: 18px;
      display: grid;
      grid-template-columns: repeat(10, 1fr);
      gap: 2px;
      align-items: end;
    }

    .spark span {
      display: block;
      border-radius: 2px;
      background: linear-gradient(180deg, rgba(84, 244, 197, 0.9), rgba(89, 213, 255, 0.58));
      animation: spark-shift 1.6s ease-in-out infinite;
    }

    .spark span:nth-child(2) { animation-delay: 80ms; }
    .spark span:nth-child(3) { animation-delay: 160ms; }
    .spark span:nth-child(4) { animation-delay: 240ms; }
    .spark span:nth-child(5) { animation-delay: 320ms; }
    .spark span:nth-child(6) { animation-delay: 400ms; }
    .spark span:nth-child(7) { animation-delay: 480ms; }
    .spark span:nth-child(8) { animation-delay: 560ms; }
    .spark span:nth-child(9) { animation-delay: 640ms; }
    .spark span:nth-child(10) { animation-delay: 720ms; }

    .workspace {
      display: grid;
      grid-template-columns: 220px 1fr;
      gap: 16px;
      align-items: start;
    }

    .ops-rail {
      position: sticky;
      top: 14px;
      border-radius: 20px;
      padding: 14px;
      border: 1px solid rgba(94, 185, 255, 0.24);
      background: linear-gradient(180deg, rgba(7, 20, 36, 0.86), rgba(8, 17, 30, 0.92));
      box-shadow: var(--shadow);
      display: grid;
      gap: 12px;
    }

    .rail-title {
      font-size: 12px;
      color: var(--accent-2);
      text-transform: uppercase;
      letter-spacing: 0.1em;
      font-family: "JetBrains Mono", monospace;
      margin: 0;
    }

    .rail-nav {
      display: grid;
      gap: 8px;
    }

    .rail-btn {
      border: 1px solid rgba(93, 184, 255, 0.2);
      background: rgba(7, 17, 30, 0.76);
      color: var(--text);
      padding: 9px 10px;
      border-radius: 10px;
      text-align: left;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: border-color 120ms ease, transform 120ms ease;
    }

    .rail-btn:hover {
      border-color: rgba(84, 244, 197, 0.48);
      transform: translateY(-1px);
    }

    .rail-meta {
      border-top: 1px solid rgba(93, 184, 255, 0.24);
      padding-top: 10px;
      font-size: 11px;
      color: var(--muted);
      line-height: 1.6;
      font-family: "JetBrains Mono", monospace;
    }

    .command-palette {
      border-radius: 14px;
      border: 1px solid rgba(93, 184, 255, 0.2);
      background: linear-gradient(180deg, rgba(6, 16, 29, 0.84), rgba(8, 18, 30, 0.94));
      padding: 10px;
      display: grid;
      gap: 8px;
      margin-bottom: 8px;
    }

    .command-label {
      margin: 0;
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
      font-family: "JetBrains Mono", monospace;
    }

    .command-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
    }

    .command-input {
      width: 100%;
      border: 1px solid rgba(93, 184, 255, 0.2);
      border-radius: 10px;
      background: rgba(7, 17, 30, 0.82);
      color: var(--text);
      padding: 10px 11px;
      font-size: 13px;
      font-family: "JetBrains Mono", monospace;
      outline: none;
    }

    .command-input:focus {
      border-color: rgba(84, 244, 197, 0.52);
      box-shadow: 0 0 0 3px rgba(84, 244, 197, 0.1);
    }

    .outside-access-box {
      border-radius: 12px;
      border: 1px solid rgba(88, 180, 235, 0.2);
      background: rgba(8, 18, 32, 0.64);
      padding: 10px;
      display: grid;
      gap: 8px;
    }

    .outside-row {
      grid-template-columns: 0.58fr 1.42fr auto;
    }

    .outside-row-send {
      grid-template-columns: 1.7fr auto;
    }

    .fieldpro-history-wrap {
      max-height: 280px;
      overflow: auto;
    }

    .timeline-box {
      background: linear-gradient(180deg, rgba(8, 19, 35, 0.86), rgba(9, 22, 40, 0.95));
      border-radius: 24px;
      border: 1px solid rgba(84, 244, 197, 0.2);
      padding: 18px;
    }

    .timeline-list {
      display: grid;
      gap: 10px;
      margin-top: 10px;
    }

    .timeline-item {
      display: grid;
      grid-template-columns: 14px 1fr;
      gap: 10px;
      align-items: start;
    }

    .timeline-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--accent-2);
      box-shadow: 0 0 0 0 rgba(84, 244, 197, 0.38);
      animation: dot-pulse 2s ease-in-out infinite;
      margin-top: 4px;
    }

    .timeline-body {
      border: 1px solid rgba(84, 236, 219, 0.2);
      background: rgba(8, 17, 30, 0.74);
      border-radius: 10px;
      padding: 8px 10px;
    }

    .timeline-title {
      margin: 0 0 4px;
      color: var(--text);
      font-size: 12px;
      font-weight: 700;
    }

    .timeline-meta {
      margin: 0;
      color: var(--muted);
      font-size: 11px;
      font-family: "JetBrains Mono", monospace;
    }

    .marketing-strip {
      margin-bottom: 16px;
      border-radius: 24px;
      border: 1px solid rgba(88, 180, 235, 0.24);
      background:
        radial-gradient(circle at 12% 8%, rgba(74, 214, 238, 0.12), transparent 44%),
        linear-gradient(170deg, rgba(7, 18, 31, 0.82), rgba(8, 19, 34, 0.94));
      box-shadow: var(--shadow);
      padding: 20px;
    }

    .marketing-head {
      display: flex;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
      align-items: end;
      margin-bottom: 14px;
    }

    .marketing-kicker {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 10px;
      border-radius: 999px;
      border: 1px solid rgba(74, 214, 238, 0.32);
      background: rgba(7, 20, 34, 0.8);
      color: #9be5f7;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 11px;
      font-family: "JetBrains Mono", monospace;
      margin-bottom: 8px;
    }

    .marketing-title {
      margin: 0;
      font-size: clamp(20px, 3vw, 30px);
      letter-spacing: -0.03em;
      font-family: "Sora", "Plus Jakarta Sans", sans-serif;
    }

    .marketing-copy {
      margin: 6px 0 0;
      color: var(--muted);
      line-height: 1.65;
      max-width: 70ch;
      font-size: 14px;
    }

    .marketing-badges {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 6px;
    }

    .marketing-badge {
      padding: 7px 10px;
      border-radius: 999px;
      border: 1px solid rgba(88, 180, 235, 0.24);
      background: rgba(9, 23, 39, 0.8);
      color: #cfe8ff;
      font-size: 12px;
      font-family: "JetBrains Mono", monospace;
    }

    .marketing-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 8px;
    }

    .marketing-card {
      border-radius: 14px;
      border: 1px solid rgba(88, 180, 235, 0.2);
      background: rgba(7, 17, 30, 0.72);
      padding: 12px;
    }

    .marketing-card h3 {
      margin: 0 0 8px;
      font-size: 14px;
      letter-spacing: -0.01em;
    }

    .marketing-card p {
      margin: 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
    }

    .user-dashboard {
      margin: 18px 0;
      border-radius: 24px;
      border: 1px solid rgba(88, 180, 235, 0.24);
      background: linear-gradient(170deg, rgba(7, 16, 30, 0.86), rgba(7, 17, 31, 0.95));
      box-shadow: var(--shadow);
      padding: 18px;
    }

    .user-dashboard-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 14px;
    }

    .dashboard-card {
      text-align: left;
      border-radius: 14px;
      border: 1px solid rgba(88, 180, 235, 0.22);
      background: rgba(7, 17, 30, 0.72);
      color: var(--text);
      padding: 14px;
      cursor: pointer;
      min-height: 118px;
    }

    .dashboard-card strong {
      display: block;
      font-size: 15px;
      margin-bottom: 8px;
      font-family: "Sora", "Plus Jakarta Sans", sans-serif;
    }

    .dashboard-card span {
      display: block;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.55;
    }

    .page-toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 14px 0;
    }

    .page-toolbar .secondary {
      font-size: 12px;
    }

    .dashboard-card.active {
      border-color: rgba(84, 244, 197, 0.62);
      box-shadow: 0 0 0 1px rgba(84, 244, 197, 0.24);
    }

    .user-page-hidden {
      display: none !important;
    }

    .marketing-cta {
      margin-top: 12px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .pricing-strip {
      margin-bottom: 16px;
      border-radius: 24px;
      border: 1px solid rgba(88, 180, 235, 0.24);
      background: linear-gradient(170deg, rgba(7, 16, 30, 0.86), rgba(7, 17, 31, 0.95));
      box-shadow: var(--shadow);
      padding: 20px;
    }

    .pricing-head {
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 12px;
      align-items: center;
    }

    .pricing-title {
      margin: 0;
      font-size: clamp(20px, 2.7vw, 28px);
      letter-spacing: -0.03em;
      font-family: "Sora", "Plus Jakarta Sans", sans-serif;
    }

    .billing-toggle {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 12px;
      font-family: "JetBrains Mono", monospace;
    }

    .billing-toggle select {
      border: 1px solid rgba(88, 180, 235, 0.24);
      border-radius: 10px;
      background: rgba(8, 18, 32, 0.84);
      color: var(--text);
      padding: 8px 10px;
      font-size: 12px;
    }

    .pricing-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 8px;
    }

    .plan-card {
      border-radius: 14px;
      border: 1px solid rgba(88, 180, 235, 0.2);
      background: rgba(8, 18, 32, 0.78);
      padding: 14px;
      display: grid;
      gap: 8px;
    }

    details.plan-card,
    details.drop-panel,
    details.card,
    details.intelligence-box,
    details.response-box,
    details.context-box,
    details.timeline-box,
    details.history-box {
      display: block;
    }

    .drop-summary {
      cursor: pointer;
      list-style-position: outside;
      color: var(--text);
    }

    .drop-summary::-webkit-details-marker {
      color: var(--accent);
    }

    .drop-summary .plan-tier {
      display: inline;
      margin-left: 4px;
    }

    .drop-body {
      display: grid;
      gap: 8px;
      margin-top: 10px;
    }

    .drop-panel {
      border-radius: 14px;
      border: 1px solid rgba(88, 180, 235, 0.2);
      background: rgba(8, 18, 32, 0.58);
      padding: 12px;
      margin-top: 10px;
    }

    .plan-card.active {
      border-color: rgba(74, 214, 238, 0.6);
      box-shadow: 0 0 0 1px rgba(74, 214, 238, 0.34);
    }

    .plan-tier {
      margin: 0;
      font-size: 15px;
      font-weight: 700;
    }

    .plan-price {
      margin: 0;
      font-size: 24px;
      font-weight: 800;
      letter-spacing: -0.03em;
    }

    .plan-meta {
      margin: 0;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.6;
    }

    .subscription-tool {
      margin-top: 12px;
      border: 1px solid rgba(88, 180, 235, 0.22);
      border-radius: 14px;
      background: rgba(7, 16, 28, 0.7);
      padding: 12px;
      display: grid;
      gap: 10px;
    }

    .subscription-row {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr auto;
      gap: 8px;
      align-items: center;
    }

    .subscription-row.meta {
      grid-template-columns: 1fr auto auto;
    }

    .subscription-input,
    .subscription-select {
      border: 1px solid rgba(88, 180, 235, 0.24);
      border-radius: 10px;
      background: rgba(8, 18, 32, 0.88);
      color: var(--text);
      padding: 10px 11px;
      font-size: 13px;
      font-family: "JetBrains Mono", monospace;
      outline: none;
    }

    .subscription-input:focus,
    .subscription-select:focus {
      border-color: rgba(74, 214, 238, 0.58);
      box-shadow: 0 0 0 3px rgba(74, 214, 238, 0.12);
    }

    .subscription-status {
      margin: 0;
      font-size: 12px;
      color: var(--muted);
      min-height: 18px;
    }

    .subscription-status.ok {
      color: #9df0d8;
    }

    .subscription-status.bad {
      color: #ffb4b4;
    }

    .subscription-admin {
      margin-top: 8px;
      border: 1px solid rgba(88, 180, 235, 0.2);
      border-radius: 12px;
      background: rgba(6, 14, 25, 0.76);
      padding: 12px;
      display: grid;
      gap: 10px;
    }

    .subscription-admin-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }

    .subscription-admin-summary {
      color: var(--muted);
      font-size: 12px;
      font-family: "JetBrains Mono", monospace;
    }

    .subscription-admin-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .subscription-table-wrap {
      overflow-x: auto;
      border: 1px solid rgba(88, 180, 235, 0.2);
      border-radius: 10px;
    }

    .subscription-table {
      width: 100%;
      border-collapse: collapse;
      min-width: 760px;
      font-size: 12px;
      font-family: "JetBrains Mono", monospace;
    }

    .subscription-table th,
    .subscription-table td {
      border-bottom: 1px solid rgba(88, 180, 235, 0.15);
      padding: 8px 10px;
      text-align: left;
      vertical-align: top;
      color: var(--text);
    }

    .subscription-table th {
      color: #a5c8e9;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      font-size: 11px;
      background: rgba(8, 18, 32, 0.9);
      position: sticky;
      top: 0;
      z-index: 1;
    }

    .subscription-pill {
      display: inline-block;
      padding: 3px 7px;
      border-radius: 999px;
      border: 1px solid rgba(84, 244, 197, 0.3);
      background: rgba(84, 244, 197, 0.12);
      color: #9df0d8;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }

    .subscription-pill.canceled {
      border-color: rgba(255, 132, 132, 0.32);
      background: rgba(255, 132, 132, 0.12);
      color: #ffb4b4;
    }

    .subscription-pill.pending {
      border-color: rgba(255, 203, 111, 0.32);
      background: rgba(255, 203, 111, 0.12);
      color: #ffd699;
    }

    .subscription-timeline {
      border: 1px solid rgba(88, 180, 235, 0.2);
      border-radius: 10px;
      background: rgba(8, 18, 32, 0.74);
      padding: 10px;
      max-height: 240px;
      overflow: auto;
      display: grid;
      gap: 8px;
    }

    .subscription-timeline-item {
      border: 1px solid rgba(88, 180, 235, 0.18);
      border-radius: 8px;
      background: rgba(5, 13, 24, 0.6);
      padding: 8px;
    }

    .subscription-timeline-item p {
      margin: 0;
      font-size: 12px;
      line-height: 1.5;
    }

    .subscription-timeline-item .meta {
      color: var(--muted);
      font-family: "JetBrains Mono", monospace;
      font-size: 11px;
      margin-top: 3px;
    }

    .grid {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 18px;
      align-items: start;
    }

    .card {
      border-radius: 28px;
      padding: 22px;
    }

    .composer {
      display: grid;
      gap: 14px;
    }

    .composer-header {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 6px;
    }

    .composer-header h2,
    .panel h2 {
      margin: 0;
      font-size: 18px;
      letter-spacing: -0.02em;
    }

    .helper {
      margin: 0;
      color: var(--muted);
      font-size: 13px;
    }

    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }

    .chip {
      appearance: none;
      border: 1px solid rgba(141, 177, 231, 0.18);
      background: linear-gradient(180deg, rgba(7, 18, 31, 0.72), rgba(8, 16, 30, 0.88));
      color: var(--text);
      padding: 9px 12px;
      border-radius: 9px;
      font-size: 13px;
      cursor: pointer;
      transition: transform 120ms ease, border-color 120ms ease, background 120ms ease;
      font-family: "JetBrains Mono", monospace;
    }

    .chip:hover {
      transform: translateY(-1px);
      border-color: rgba(125, 211, 252, 0.5);
      background: rgba(8, 20, 35, 0.78);
    }

    textarea {
      width: 100%;
      min-height: 150px;
      resize: vertical;
      border-radius: 22px;
      border: 1px solid rgba(141, 177, 231, 0.18);
      background: linear-gradient(180deg, rgba(7, 15, 28, 0.92), rgba(6, 13, 24, 0.98));
      color: var(--text);
      padding: 16px 18px;
      font-size: 16px;
      line-height: 1.55;
      outline: none;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
    }

    textarea:focus {
      border-color: rgba(125, 211, 252, 0.65);
      box-shadow: 0 0 0 4px rgba(125, 211, 252, 0.08);
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }

    button {
      border: 0;
      border-radius: 14px;
      padding: 12px 16px;
      font-weight: 700;
      cursor: pointer;
      transition: transform 120ms ease, opacity 120ms ease, box-shadow 120ms ease;
    }

    button:hover { transform: translateY(-1px); }

    button:disabled {
      cursor: progress;
      opacity: 0.7;
      transform: none;
    }

    .primary {
      background: linear-gradient(135deg, var(--accent), #84f4c5);
      color: #02121f;
      box-shadow: 0 12px 30px rgba(89, 213, 255, 0.24);
    }

    .secondary {
      background: rgba(7, 14, 25, 0.66);
      color: var(--text);
      border: 1px solid rgba(141, 177, 231, 0.2);
    }

    .panel {
      display: grid;
      gap: 14px;
    }

    .intelligence-box {
      background: linear-gradient(180deg, rgba(7, 14, 25, 0.82), rgba(9, 20, 35, 0.94));
      border-radius: 24px;
      border: 1px solid rgba(125, 211, 252, 0.16);
      padding: 18px;
    }

    .intel-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-top: 14px;
    }

    .intel-item {
      border-radius: 18px;
      padding: 12px 14px;
      background: rgba(11, 23, 40, 0.72);
      border: 1px solid rgba(141, 177, 231, 0.12);
    }

    .intel-label {
      display: block;
      color: var(--muted);
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 6px;
    }

    .intel-value {
      color: var(--text);
      font-size: 14px;
      line-height: 1.45;
      font-weight: 600;
    }

    .intel-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }

    .intel-tag {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 10px;
      border-radius: 999px;
      background: rgba(86, 242, 193, 0.12);
      color: #baf7ea;
      border: 1px solid rgba(86, 242, 193, 0.18);
      font-size: 12px;
      letter-spacing: 0.02em;
    }

    .response-box {
      background: var(--panel-strong);
      border-radius: 24px;
      border: 1px solid var(--line);
      padding: 18px;
      min-height: 180px;
    }

    .msg {
      white-space: pre-wrap;
      line-height: 1.65;
      color: var(--text);
      margin: 0;
    }

    .small {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
    }

    .context-box {
      background: rgba(7, 14, 25, 0.72);
      border-radius: 24px;
      border: 1px solid rgba(141, 177, 231, 0.14);
      padding: 18px;
      min-height: 180px;
      overflow: auto;
    }

    .history-box {
      background: linear-gradient(180deg, rgba(7, 14, 25, 0.88), rgba(10, 24, 42, 0.96));
      border-radius: 24px;
      border: 1px solid rgba(125, 211, 252, 0.14);
      padding: 18px;
      min-height: 180px;
    }

    .history-list {
      display: grid;
      gap: 10px;
      margin-top: 12px;
    }

    .history-item {
      border-radius: 18px;
      padding: 12px 14px;
      background: rgba(11, 23, 40, 0.72);
      border: 1px solid rgba(141, 177, 231, 0.12);
    }

    .history-meta {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 8px;
    }

    .history-user,
    .history-bot {
      margin: 0;
      font-size: 13px;
      line-height: 1.55;
      color: var(--text);
    }

    .history-user {
      color: #cde3ff;
      margin-bottom: 8px;
    }

    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      color: #bfd0e8;
      font-size: 12px;
      line-height: 1.7;
    }

    .footer {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 16px;
      color: var(--muted);
      font-size: 12px;
    }

    .kbd {
      border: 1px solid rgba(141, 177, 231, 0.16);
      border-bottom-width: 2px;
      background: rgba(7, 14, 25, 0.66);
      padding: 2px 8px;
      border-radius: 8px;
      color: var(--text);
    }

    @media (max-width: 960px) {
      .workspace { grid-template-columns: 1fr; }
      .ops-rail { position: static; }
      .hero, .grid { grid-template-columns: 1fr; }
      .metric-deck { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .marketing-grid { grid-template-columns: 1fr; }
      .pricing-grid { grid-template-columns: 1fr; }
      .subscription-row { grid-template-columns: 1fr; }
      .stats { grid-template-columns: 1fr; }
      .tech-ribbon { grid-template-columns: 1fr; }
      .status-shell { grid-template-columns: 124px 1fr; }
    }

    @media (max-width: 640px) {
      .wrap { width: min(100vw - 18px, 1200px); padding-top: 14px; }
      .metric-deck { grid-template-columns: 1fr; }
      .command-row { grid-template-columns: 1fr; }
      .brand, .status-card, .card { border-radius: 22px; padding: 18px; }
      .actions { display: grid; grid-template-columns: 1fr; }
      button { width: 100%; }
      .status-shell { grid-template-columns: 1fr; }
      .human-stage { width: 128px; height: 212px; margin: 0 auto; }
    }

    @media (prefers-reduced-motion: reduce) {
      .brand::before,
      body::before,
      .ambient-orb,
      .ambient-beam,
      .avatar,
      .avatar-halo,
      .avatar-eye,
      .avatar-smile,
      .amara-presence::before,
      .emotion-aura,
      .portrait-motion,
      .amara-portrait,
      .photo-blink,
      .speech-wave span,
      .human-placeholder .dot {
        animation: none;
      }
    }
  </style>
</head>
<body>
  <div class="ambient-orb orb-a" aria-hidden="true"></div>
  <div class="ambient-orb orb-b" aria-hidden="true"></div>
  <div class="ambient-beam" aria-hidden="true"></div>
  <div class="wrap">
    <div class="hero">
      <section class="brand">
        <div class="eyebrow">FieldOps Intelligence Layer</div>
        <h1>Amara Live</h1>
        <p class="lead">A responsive assistant workspace for FieldOps, support, coaching, and planning. The interface is designed to feel like a live operations console, not a generic chat form.</p>
        <div class="tech-ribbon">
          <span>Realtime telemetry</span>
          <span>Adaptive routing</span>
          <span>Ops-grade memory</span>
        </div>
        <div class="metric-deck">
          <div class="metric-card">
            <span class="metric-name">Provider</span>
            <div class="metric-value" id="metric-provider">AUTO</div>
            <div class="spark" id="metric-provider-spark" aria-hidden="true"></div>
          </div>
          <div class="metric-card">
            <span class="metric-name">Session turns</span>
            <div class="metric-value" id="metric-turns">0</div>
            <div class="spark" id="metric-turns-spark" aria-hidden="true"></div>
          </div>
          <div class="metric-card">
            <span class="metric-name">Pipeline health</span>
            <div class="metric-value" id="metric-health">Stable</div>
            <div class="spark" id="metric-health-spark" aria-hidden="true"></div>
          </div>
          <div class="metric-card">
            <span class="metric-name">Confidence</span>
            <div class="metric-value" id="metric-confidence">50%</div>
            <div class="spark" id="metric-confidence-spark" aria-hidden="true"></div>
          </div>
        </div>
        <div class="stats">
          <div class="stat">
            <span class="label">Mode</span>
            <div class="value">Guided troubleshooting</div>
          </div>
          <div class="stat">
            <span class="label">Focus</span>
            <div class="value">Panelboard and field support</div>
          </div>
          <div class="stat">
            <span class="label">Shortcut</span>
            <div class="value"><span class="kbd">Enter</span> sends, <span class="kbd">Shift</span>+<span class="kbd">Enter</span> adds a line</div>
          </div>
        </div>
      </section>
      <aside class="status-card">
        <div class="status-shell">
          <div class="human-stage" id="avatar-wrap" aria-label="Amara avatar, neutral emotion">
            <video id="human-video" class="human-video" autoplay playsinline muted></video>
            <div id="amara-presence" class="amara-presence" data-emotion="neutral" style="--emotion-level:0.5">
              <div class="emotion-aura" aria-hidden="true"></div>
              <div class="portrait-motion">
                <img id="amara-portrait" class="amara-portrait" src="/assets/amara-portrait-v2.png" alt="Amara, the FieldOps AI assistant" />
              </div>
              <span class="photo-blink left" aria-hidden="true"></span>
              <span class="photo-blink right" aria-hidden="true"></span>
              <div class="emotion-chip" aria-live="polite">
                <span id="avatar-emotion-label">Neutral</span>
                <span class="emotion-meter" aria-hidden="true"><span id="avatar-emotion-meter"></span></span>
              </div>
              <div class="speech-wave" aria-hidden="true"><span></span><span></span><span></span><span></span><span></span></div>
            </div>
            <div id="human-placeholder" class="human-placeholder" style="display:none"></div>
            <div class="human-overlay"></div>
            <div class="avatar-badge" id="avatar-badge">Amara</div>
          </div>
          <div>
            <div class="status-pill" id="provider-pill">Provider: checking...</div>
            <h2 style="margin:16px 0 10px; font-size: 22px; letter-spacing: -0.03em; font-family: 'Sora', 'Plus Jakarta Sans', sans-serif;">Designed for technician flow</h2>
            <p class="status-note" id="provider-note">Use the prompt chips to jump into common field scenarios, then review the response and structured context side by side.</p>
            <span class="status-soft" id="avatar-status">AI Human Modes 1 + 2 Ready</span>
            <div class="human-actions">
              <button class="human-btn" id="enable-human-feed" type="button" onclick="startAIHumanRealtime()">Use Optional Live Feed</button>
              <div class="human-row">
                <select id="voice-select" class="human-select"></select>
                <label class="human-toggle"><input type="checkbox" id="voice-enabled" checked /> Voice</label>
              </div>
              <div class="voice-meta" id="voice-meta">Voices loaded: checking...</div>
              <div class="provider-controls">
                <div class="provider-row">
                  <select id="provider-mode-select" class="human-select" aria-label="Provider mode">
                    <option value="ollama">Ollama mode</option>
                    <option value="openai">OpenAI mode</option>
                    <option value="auto">Auto mode</option>
                  </select>
                  <button class="human-btn" id="apply-provider-mode" type="button" onclick="applyProviderMode()">Change mode</button>
                </div>
                <div class="provider-row">
                  <button class="human-btn" id="install-amara-btn" type="button" onclick="installAmaraApp()">Install Amara</button>
                </div>
                <div class="voice-meta" id="install-amara-status">Installable on supported phone, tablet, and desktop browsers.</div>
              </div>
            </div>
          </div>
        </div>
        <div class="small">Backend: FastAPI + SQLite memory<br />Frontend: single-page HTML, CSS, and vanilla JavaScript</div>
      </aside>
    </div>

    <section class="user-dashboard" id="user-dashboard" data-user-page="dashboard">
      <div class="marketing-head">
        <div>
          <div class="marketing-kicker">User Dashboard</div>
          <h2 class="marketing-title">Choose one workspace page.</h2>
          <p class="marketing-copy">Each normal user tool opens on its own page so the app stays clean and focused.</p>
        </div>
      </div>
      <div class="user-dashboard-grid">
        <button class="dashboard-card" type="button" data-page-card="scanner" onclick="navigateUserPage('scanner')"><strong>Scanner Database</strong><span>QR codes, serials, asset records, and lookup history.</span></button>
        <button class="dashboard-card" type="button" data-page-card="command" onclick="navigateUserPage('command')"><strong>Command Prompt</strong><span>Ask Amara for field support, summaries, and decisions.</span></button>
        <button class="dashboard-card" type="button" data-page-card="design" onclick="navigateUserPage('design')"><strong>Design Intelligence</strong><span>Intent, urgency, structure, tags, and current analysis.</span></button>
        <button class="dashboard-card" type="button" data-page-card="next" onclick="navigateUserPage('next')"><strong>Next Course</strong><span>Forward action plan from the current job context.</span></button>
        <button class="dashboard-card" type="button" data-page-card="response" onclick="navigateUserPage('response')"><strong>Response</strong><span>Amara's latest answer in a single focused page.</span></button>
        <button class="dashboard-card" type="button" data-page-card="context" onclick="navigateUserPage('context')"><strong>Context</strong><span>Current session state and structured assistant context.</span></button>
        <button class="dashboard-card" type="button" data-page-card="timeline" onclick="navigateUserPage('timeline')"><strong>System Timeline</strong><span>Live events from provider routing and command execution.</span></button>
        <button class="dashboard-card" type="button" data-page-card="history" onclick="navigateUserPage('history')"><strong>Conversation Log</strong><span>Recent local SQLite memory and previous exchanges.</span></button>
      </div>
    </section>

    <div class="page-toolbar" id="user-page-toolbar" style="display:none;">
      <button class="secondary" type="button" onclick="navigateUserPage('dashboard')">Dashboard</button>
      <button class="secondary" type="button" onclick="navigateUserPage('scanner')">Scanner</button>
      <button class="secondary" type="button" onclick="navigateUserPage('command')">Command</button>
      <button class="secondary" type="button" onclick="navigateUserPage('design')">Intelligence</button>
      <button class="secondary" type="button" onclick="navigateUserPage('next')">Next Course</button>
      <button class="secondary" type="button" onclick="navigateUserPage('response')">Response</button>
      <button class="secondary" type="button" onclick="navigateUserPage('context')">Context</button>
      <button class="secondary" type="button" onclick="navigateUserPage('timeline')">Timeline</button>
      <button class="secondary" type="button" onclick="navigateUserPage('history')">History</button>
    </div>

    <section class="marketing-strip" id="scanner-panel" data-user-page="scanner">
      <div class="marketing-head">
        <div>
          <div class="marketing-kicker">Scanner Database</div>
          <h2 class="marketing-title">World asset lookup for QR codes and serial numbers.</h2>
          <p class="marketing-copy">Scan, save, and search equipment identifiers with manufacturer, model, location, and field notes in the local Amara database.</p>
        </div>
        <div class="marketing-badges">
          <span class="marketing-badge">QR codes</span>
          <span class="marketing-badge">Serial numbers</span>
          <span class="marketing-badge">Asset records</span>
        </div>
      </div>

      <details class="plan-card" id="scanner-tool" style="margin-top: 16px;" open>
        <summary class="drop-summary"><h3 class="plan-tier">QR and Serial Scanner</h3></summary>
        <div class="drop-body">
        <div class="command-row outside-row">
          <input id="scanner-code" class="command-input" placeholder="QR code, barcode, or asset tag" />
          <select id="scanner-code-type" class="command-input" aria-label="Code type">
            <option value="qr" selected>QR code</option>
            <option value="barcode">Barcode</option>
            <option value="serial">Serial</option>
            <option value="asset_tag">Asset tag</option>
            <option value="other">Other</option>
          </select>
          <button class="primary" type="button" onclick="saveScannerRecord()">Save Scan</button>
          <button class="secondary" type="button" onclick="lookupScannerRecord()">Lookup</button>
        </div>
        <div class="command-row outside-row">
          <input id="scanner-serial" class="command-input" placeholder="Serial number" />
          <input id="scanner-manufacturer" class="command-input" placeholder="Manufacturer" />
          <input id="scanner-model" class="command-input" placeholder="Model" />
          <input id="scanner-location" class="command-input" placeholder="Location" />
        </div>
        <div class="command-row outside-row-send">
          <input id="scanner-notes" class="command-input" placeholder="Field notes" />
          <button class="secondary" type="button" onclick="startScannerCamera()">Open Camera Scanner</button>
          <button class="secondary" type="button" onclick="loadScannerRecords()">Refresh Database</button>
        </div>
        <video id="scanner-camera" style="display:none; width:100%; max-height:280px; border-radius:14px; margin-top:12px; background:#0d1321;" muted playsinline></video>
        <p id="scanner-status" class="subscription-status">Scanner database ready.</p>
        </div>
      </details>

      <details class="subscription-table-wrap drop-panel" style="margin-top: 14px;" open>
        <summary class="drop-summary"><h3 class="plan-tier">Scanner Records</h3></summary>
        <table class="subscription-table">
          <thead>
            <tr>
              <th>Code</th>
              <th>Type</th>
              <th>Serial</th>
              <th>Manufacturer</th>
              <th>Model</th>
              <th>Location</th>
              <th>Scans</th>
              <th>Updated</th>
            </tr>
          </thead>
          <tbody id="scanner-records-body">
            <tr><td colspan="8" style="color: var(--muted);">Loading scanner database...</td></tr>
          </tbody>
        </table>
      </details>

      <details class="plan-card" id="customer-system-setup-panel" style="margin-top: 16px;" open>
        <summary class="drop-summary"><h3 class="plan-tier">Customer System Setup Intake</h3></summary>
        <div class="drop-body">
        <p class="plan-meta">Customer side is data entry only. Purchase verification or higher-end approval controls customization and setup activation.</p>
        <div class="command-row outside-row">
          <input id="setup-customer-name" class="command-input" placeholder="Customer name" />
          <input id="setup-customer-email" class="command-input" placeholder="Customer email" />
          <input id="setup-company-name" class="command-input" placeholder="Company or site" />
          <input id="setup-phone" class="command-input" placeholder="Phone" />
        </div>
        <div class="command-row outside-row">
          <input id="setup-industry" class="command-input" placeholder="Industry or trade" />
          <input id="setup-current-tools" class="command-input" placeholder="Current tools or systems" />
          <input id="setup-internet-url" class="command-input" placeholder="Website, profile, or source URL" />
          <input id="setup-subscription-id" class="command-input" placeholder="Purchase/subscription ID optional" />
        </div>
        <div class="command-row outside-row-send">
          <textarea id="setup-system-goal" class="command-input" rows="3" placeholder="What system should Amara prepare for this customer?"></textarea>
          <textarea id="setup-database-notes" class="command-input" rows="3" placeholder="Customer database notes: assets, locations, users, workflows"></textarea>
        </div>
        <div class="command-row outside-row-send">
          <input id="setup-customization" class="command-input" placeholder="Requested customization for higher-end approval" />
          <button class="primary" id="setup-submit-btn" type="button" onclick="submitCustomerSetupRequest()">Submit Setup Data</button>
        </div>
        <p id="setup-status" class="subscription-status">Setup intake ready.</p>
        </div>
      </details>

      <details class="plan-card" id="amara-control-panel" style="display:none; margin-top: 16px;" open>
        <summary class="drop-summary"><h3 class="plan-tier">Amara Control Path</h3></summary>
        <div class="drop-body">
        <p class="plan-meta">Free operation is enabled. Amara prepares answers and app changes, and any change request stays permission-based.</p>
        <div class="command-row outside-row-send">
          <button class="secondary" type="button" onclick="window.open('/amara/workbench', '_blank')">Open Separate Amara Workbench</button>
        </div>
        <details class="drop-panel" open>
          <summary class="drop-summary"><h3 class="plan-tier">Factual Internet Answers</h3></summary>
          <div class="drop-body">
        <div class="command-row outside-row">
          <input id="amara-answer-question" class="command-input" placeholder="Ask for a truthful, factual internet-backed answer" />
          <label class="human-toggle"><input id="amara-answer-search" type="checkbox" checked /> Search web</label>
          <button class="primary" type="button" onclick="askInternetAnswer()">Generate Factual Answer</button>
        </div>
        <div class="command-row outside-row-send">
          <textarea id="amara-answer-sources" class="command-input" rows="3" placeholder="Optional source URLs, one per line"></textarea>
        </div>
        <p id="amara-answer-status" class="subscription-status">Internet answer path ready.</p>
        <div id="amara-answer-output" class="subscription-timeline-item" style="margin-top:10px; display:none;"></div>
          </div>
        </details>

        <details class="drop-panel" open>
          <summary class="drop-summary"><h3 class="plan-tier">Connected App Control</h3></summary>
          <div class="drop-body">
        <div class="command-row outside-row" style="margin-top: 14px;">
          <input id="connected-app-name" class="command-input" value="FieldPro Elite" placeholder="Connected app name" />
          <input id="connected-app-url" class="command-input" placeholder="Connected app URL or local endpoint" />
          <input id="connected-app-scope" class="command-input" value="read_status_prepare_changes" placeholder="Control scope" />
          <button class="secondary" type="button" onclick="saveConnectedApp()">Connect App</button>
        </div>
        <div class="command-row outside-row-send">
          <input id="control-change-summary" class="command-input" placeholder="Describe the change Amara should prepare" />
          <label class="human-toggle"><input id="control-permission-granted" type="checkbox" /> Owner permission granted</label>
          <button class="secondary" type="button" onclick="requestControlChange()">Log Change Request</button>
        </div>
        <div class="command-row outside-row" style="margin-top: 10px;">
          <select id="control-action" class="command-input" aria-label="Approved control action">
            <option value="run_all" selected>Run every approved check</option>
            <option value="health_check">Health check</option>
            <option value="provider_status">Provider status</option>
            <option value="connected_apps">Connected apps</option>
            <option value="scanner_records">Scanner records</option>
            <option value="runtime_state">Runtime state</option>
          </select>
          <label class="human-toggle"><input id="control-action-permission" type="checkbox" /> Allow run</label>
          <button class="primary" type="button" onclick="runControlAction()">Run Approved Action</button>
        </div>
        <p id="amara-control-status" class="subscription-status">Connected apps: syncing.</p>
        <pre id="control-action-output" class="context" style="display:none; margin-top:10px; white-space:pre-wrap;"></pre>
          </div>
        </details>

        <details class="drop-panel" id="elite-coder-panel" open>
          <summary class="drop-summary"><h3 class="plan-tier">Elite Coder Mode</h3></summary>
          <div class="drop-body">
          <p class="plan-meta">Owner-only coding brain for implementation plans, debugging paths, code review, and validation strategy.</p>
          <div class="command-row outside-row">
            <select id="coder-mode" class="command-input" aria-label="Coder mode">
              <option value="implement" selected>Implement</option>
              <option value="debug">Debug</option>
              <option value="review">Review</option>
              <option value="refactor">Refactor</option>
              <option value="test">Test</option>
            </select>
            <label class="human-toggle"><input id="coder-permission" type="checkbox" /> Allow coder assist</label>
            <button class="primary" type="button" onclick="runCoderAssist()">Ask Elite Coder</button>
            <button class="secondary" id="coder-do-task-main" type="button" onclick="doApprovedCoderTask()" disabled>Do Approved Task</button>
          </div>
          <div class="command-row outside-row-send">
            <textarea id="coder-task" class="command-input" rows="4" placeholder="Describe the coding task, bug, review, or feature"></textarea>
          </div>
          <div class="command-row outside-row-send">
            <input id="coder-target-files" class="command-input" placeholder="Optional target files, comma-separated" />
          </div>
          <p id="coder-status" class="subscription-status">Elite Coder Mode ready after owner unlock.</p>
          <pre id="coder-output" class="context" style="display:none; margin-top:10px; white-space:pre-wrap;"></pre>
          </div>
        </details>

        <details class="subscription-table-wrap drop-panel" style="margin-top: 10px;" open>
          <summary class="drop-summary"><h3 class="plan-tier">Connected Apps</h3></summary>
          <table class="subscription-table">
            <thead>
              <tr>
                <th>App</th>
                <th>URL</th>
                <th>Scope</th>
                <th>Status</th>
                <th>Permission</th>
              </tr>
            </thead>
            <tbody id="connected-apps-body">
              <tr><td colspan="5" style="color: var(--muted);">Loading connected apps...</td></tr>
            </tbody>
          </table>
        </details>
        <details class="subscription-table-wrap drop-panel" style="margin-top: 10px;" open>
          <summary class="drop-summary"><h3 class="plan-tier">Customer Setup Approval Queue</h3></summary>
          <div class="command-row outside-row" style="margin-top: 10px;">
            <input id="setup-approval-id" class="command-input" placeholder="Setup request ID" />
            <input id="setup-approver" class="command-input" value="owner" placeholder="Approver" />
            <button class="secondary" type="button" onclick="loadCustomerSetupQueue()">Refresh Queue</button>
            <button class="primary" id="setup-approve-btn" type="button" onclick="approveCustomerSetupRequest()">Approve Customization</button>
          </div>
          <div class="command-row outside-row-send">
            <textarea id="setup-approval-notes" class="command-input" rows="3" placeholder="Customization notes approved for higher-end setup"></textarea>
          </div>
          <p id="setup-queue-status" class="subscription-status">Owner approval required to load setup queue.</p>
          <table class="subscription-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Customer</th>
                <th>Company</th>
                <th>Status</th>
                <th>Purchase</th>
                <th>Updated</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody id="setup-queue-body">
              <tr><td colspan="7" style="color: var(--muted);">Unlock owner mode to review customer setup requests.</td></tr>
            </tbody>
          </table>
        </details>
        </div>
      </details>
    </section>

    <div class="workspace" id="user-workspace-shell">
      <aside class="ops-rail" id="ops-rail">
        <p class="rail-title">Mission Control</p>
        <div class="rail-nav">
          <button class="rail-btn" type="button" onclick="navigateUserPage('command')">Command Center</button>
          <button class="rail-btn" type="button" onclick="navigateUserPage('scanner')">Scanner Database</button>
          <button class="rail-btn" type="button" onclick="navigateUserPage('design')">Intelligence Panel</button>
          <button class="rail-btn" type="button" onclick="navigateUserPage('timeline')">System Timeline</button>
          <button class="rail-btn" type="button" onclick="navigateUserPage('history')">Conversation Log</button>
        </div>
        <div class="rail-meta" id="rail-meta">
          Sync: pending<br />
          Health: pending<br />
          Mode: pending
        </div>
      </aside>

    <div class="grid">
      <details class="card composer" id="command-center" data-user-page="command" open>
        <summary class="drop-summary">
        <div class="composer-header">
          <div>
            <h2>Command Prompt</h2>
            <p class="helper">Ask for troubleshooting, summaries, coaching, or decision support.</p>
          </div>
          <div class="small" id="session-state">State: ready</div>
        </div>
        </summary>
        <div class="drop-body">

        <div class="command-palette">
          <p class="command-label">Command palette</p>
          <div class="command-row">
            <input id="command-palette" class="command-input" list="command-options" placeholder="Try: /panelboard, /status, /customer-update, /checklist, /scan" />
            <button class="secondary" id="command-run-btn" type="button" onclick="applyCommandPalette()">Run</button>
          </div>
          <datalist id="command-options">
            <option value="/panelboard" />
            <option value="/status" />
            <option value="/customer-update" />
            <option value="/checklist" />
            <option value="/scan" />
          </datalist>
        </div>

        <div class="outside-access-box" id="basic-access-box" style="display:none;">
          <p class="command-label">Owner App Control</p>
          <p class="helper" id="basic-access-note">Owner lane is separate from the user job workspace.</p>
          <p class="helper" id="owner-session-status">Owner session: locked</p>
          <div class="command-row outside-row-send">
            <button class="secondary" type="button" onclick="hideOwnerLane()">Back to User Workspace</button>
          </div>
          <div class="command-row outside-row-send" style="margin-top:8px;">
            <input id="owner-pin-input" class="command-input" type="password" placeholder="Owner PIN" />
            <button class="secondary" id="owner-unlock-btn" type="button" onclick="unlockOwnerMode()">Owner Unlock</button>
          </div>
          <div class="command-row outside-row-send">
            <button class="secondary" type="button" onclick="lockOwnerMode()">Lock Owner Mode</button>
          </div>
        </div>

        <div class="chips">
          <button class="chip" type="button" onclick="setPrompt('Help me troubleshoot panelboard PNL-001 that has no power.')">No power on panelboard</button>
          <button class="chip" type="button" onclick="setPrompt('Draft a customer update for an outage investigation.')">Customer update draft</button>
          <button class="chip" type="button" onclick="setPrompt('Summarize the current emotional and technical context.')">Summarize context</button>
          <button class="chip" type="button" onclick="setPrompt('Give me a step-by-step field verification checklist.')">Field checklist</button>
        </div>

        <div class="command-row dialogue-row">
          <label class="command-label" for="dialogue-speaker">Speaker</label>
          <select id="dialogue-speaker" class="command-input">
            <option value="me">Me / owner</option>
            <option value="customer">Customer</option>
            <option value="both">Shared room</option>
          </select>
          <label class="command-label" for="dialogue-audience">Reply for</label>
          <select id="dialogue-audience" class="command-input">
            <option value="me">Me / owner</option>
            <option value="customer">Customer</option>
            <option value="both">Both</option>
          </select>
        </div>

        <textarea id="message" placeholder="Talk to Amara..."></textarea>

        <div class="actions">
          <button class="primary" id="send-btn" onclick="send()">Send to Amara</button>
          <button class="secondary" onclick="getState()">Refresh State</button>
          <button class="secondary" onclick="resetChat()">Reset Chat</button>
        </div>

        <div class="footer">
          <div>Responses are stored locally in SQLite memory.</div>
          <div>Tip: press <span class="kbd">Enter</span> to send from the editor.</div>
        </div>
        </div>
      </details>

      <section class="panel" id="intel-panel">
        <details class="intelligence-box" id="design-panel" data-user-page="design" open>
          <summary class="drop-summary"><h2 style="margin:0;">Design Intelligence</h2></summary>
          <div class="drop-body">
          <p class="helper" id="design-summary">Adaptive layout: waiting for a prompt.</p>
          <div class="intel-grid">
            <div class="intel-item">
              <span class="intel-label">Intent</span>
              <div class="intel-value" id="intel-intent">General chat</div>
            </div>
            <div class="intel-item">
              <span class="intel-label">Urgency</span>
              <div class="intel-value" id="intel-urgency">Low</div>
            </div>
            <div class="intel-item">
              <span class="intel-label">Structure</span>
              <div class="intel-value" id="intel-structure">Open-ended</div>
            </div>
            <div class="intel-item">
              <span class="intel-label">Next action</span>
              <div class="intel-value" id="intel-next">Ask for more detail</div>
            </div>
          </div>
          <div class="intel-tags" id="intel-tags"></div>
          </div>
        </details>
        <details class="card response-box" id="next-course-panel" data-user-page="next" open>
          <summary class="drop-summary"><h2>Next Course of Action</h2></summary>
          <div class="drop-body">
          <p class="helper" id="next-course-summary">Amara will think ahead from the current prompt and response.</p>
          <div id="next-course-list" class="history-list">
            <div class="history-item">
              <p class="history-user">Immediate: Ask Amara a question or choose a field workflow.</p>
              <p class="history-bot">Next: Amara will turn the answer into a forward plan.</p>
            </div>
          </div>
          <button class="secondary" type="button" onclick="sendNextCourseToPrompt()">Use This Plan</button>
          </div>
        </details>
        <details class="card response-box" id="response-panel" data-user-page="response" open>
          <summary class="drop-summary"><h2>Response</h2></summary>
          <div class="drop-body">
          <p id="response" class="msg">Amara is ready.</p>
          </div>
        </details>
        <details class="card context-box" id="context-panel" data-user-page="context" open>
          <summary class="drop-summary"><h2 style="margin-bottom: 10px;">Context</h2></summary>
          <div class="drop-body">
          <pre id="context" class="small"></pre>
          </div>
        </details>
        <details class="timeline-box" id="timeline-panel" data-user-page="timeline" open>
          <summary class="drop-summary"><h2 style="margin:0;">System Health Timeline</h2></summary>
          <div class="drop-body">
          <p class="helper" style="margin-top:8px;">Live events from provider routing, state refresh, and command execution.</p>
          <div id="health-timeline" class="timeline-list">
            <div class="timeline-item">
              <span class="timeline-dot"></span>
              <div class="timeline-body">
                <p class="timeline-title">Timeline initialized</p>
                <p class="timeline-meta">Waiting for new events...</p>
              </div>
            </div>
          </div>
          </div>
        </details>
        <details class="history-box" id="history-panel" data-user-page="history" open>
          <summary class="drop-summary"><h2 style="margin:0;">Recent Conversation</h2></summary>
          <div class="drop-body">
          <p class="helper" style="margin-top:8px;">Loaded from local SQLite memory for the current user.</p>
          <div id="history" class="history-list">
            <div class="small">No history loaded yet.</div>
          </div>
          </div>
        </details>
      </section>
    </div>
    </div>
  </div>

<script>
const messageInput = document.getElementById('message');
const responseEl = document.getElementById('response');
const contextEl = document.getElementById('context');
const sendBtn = document.getElementById('send-btn');
const sessionStateEl = document.getElementById('session-state');
const designSummaryEl = document.getElementById('design-summary');
const intelIntentEl = document.getElementById('intel-intent');
const intelUrgencyEl = document.getElementById('intel-urgency');
const intelStructureEl = document.getElementById('intel-structure');
const intelNextEl = document.getElementById('intel-next');
const intelTagsEl = document.getElementById('intel-tags');
const nextCourseSummaryEl = document.getElementById('next-course-summary');
const nextCourseListEl = document.getElementById('next-course-list');
const historyEl = document.getElementById('history');
const avatarWrapEl = document.getElementById('avatar-wrap');
const avatarBadgeEl = document.getElementById('avatar-badge');
const avatarStatusEl = document.getElementById('avatar-status');
const avatarPresenceEl = document.getElementById('amara-presence');
const avatarEmotionLabelEl = document.getElementById('avatar-emotion-label');
const humanVideoEl = document.getElementById('human-video');
const humanPlaceholderEl = document.getElementById('human-placeholder');
const enableHumanFeedBtnEl = document.getElementById('enable-human-feed');
const voiceSelectEl = document.getElementById('voice-select');
const voiceEnabledEl = document.getElementById('voice-enabled');
const voiceMetaEl = document.getElementById('voice-meta');
const providerPillEl = document.getElementById('provider-pill');
const providerNoteEl = document.getElementById('provider-note');
const providerModeSelectEl = document.getElementById('provider-mode-select');
const applyProviderModeBtnEl = document.getElementById('apply-provider-mode');
const installAmaraBtnEl = document.getElementById('install-amara-btn');
const installAmaraStatusEl = document.getElementById('install-amara-status');
const commandPaletteEl = document.getElementById('command-palette');
const dialogueSpeakerEl = document.getElementById('dialogue-speaker');
const dialogueAudienceEl = document.getElementById('dialogue-audience');
const outsideChannelEl = document.getElementById('outside-channel');
const outsideAudienceEl = document.getElementById('outside-audience');
const outsideAdsBtnEl = document.getElementById('outside-ads-btn');
const outsideSendTargetEl = document.getElementById('outside-send-target');
const outsideSendBtnEl = document.getElementById('outside-send-btn');
const fieldProCompanyEl = document.getElementById('fieldpro-company');
const fieldProCompanyEmailEl = document.getElementById('fieldpro-company-email');
const fieldProSubscriptionIdEl = document.getElementById('fieldpro-subscription-id');
const fieldProTargetEl = document.getElementById('fieldpro-target');
const fieldProApproverEl = document.getElementById('fieldpro-approver');
const fieldProApprovalPinEl = document.getElementById('fieldpro-approval-pin');
const fieldProRequestBtnEl = document.getElementById('fieldpro-request-btn');
const fieldProApproveBtnEl = document.getElementById('fieldpro-approve-btn');
const fieldProSendBtnEl = document.getElementById('fieldpro-send-btn');
const fieldProHistoryFilterEl = document.getElementById('fieldpro-history-filter');
const fieldProHistoryBodyEl = document.getElementById('fieldpro-history-body');
const fieldProHistoryStatusEl = document.getElementById('fieldpro-history-status');
const metricProviderEl = document.getElementById('metric-provider');
const metricTurnsEl = document.getElementById('metric-turns');
const metricHealthEl = document.getElementById('metric-health');
const metricConfidenceEl = document.getElementById('metric-confidence');
const metricProviderSparkEl = document.getElementById('metric-provider-spark');
const metricTurnsSparkEl = document.getElementById('metric-turns-spark');
const metricHealthSparkEl = document.getElementById('metric-health-spark');
const metricConfidenceSparkEl = document.getElementById('metric-confidence-spark');
const railMetaEl = document.getElementById('rail-meta');
const healthTimelineEl = document.getElementById('health-timeline');
const pricingGridEl = document.getElementById('pricing-grid');
const billingCycleEl = document.getElementById('billing-cycle');
const subscriptionEmailEl = document.getElementById('subscription-email');
const subscriptionPlanEl = document.getElementById('subscription-plan');
const subscriptionCouponEl = document.getElementById('subscription-coupon');
const subscriptionTrialEl = document.getElementById('subscription-trial');
const subscribeBtnEl = document.getElementById('subscribe-btn');
const subscriptionStatusEl = document.getElementById('subscription-status');
const subscriptionAdminSummaryEl = document.getElementById('subscription-admin-summary');
const subscriptionAdminBodyEl = document.getElementById('subscription-admin-body');
const subscriptionTimelineEl = document.getElementById('subscription-timeline');
const outsideAccessBoxEl = document.getElementById('outside-access-box');
const basicAccessBoxEl = document.getElementById('basic-access-box');
const basicAccessNoteEl = document.getElementById('basic-access-note');
const ownerSessionStatusEl = document.getElementById('owner-session-status');
const subscriptionAdminPanelEl = document.getElementById('subscription-admin-panel');
const opsRailEl = document.getElementById('ops-rail');
const platformPromoCtaEl = document.getElementById('platform-promo-cta');
const fieldProPurchaseCoverEl = document.getElementById('fieldpro-purchase-cover');
const fieldProVideoPanelEl = document.getElementById('fieldpro-video-panel');
const fieldProVideoStatusEl = document.getElementById('fieldpro-video-status');
const fieldProPromoVideoEl = document.getElementById('fieldpro-amara-promo-video');
const adSpotlightEl = document.getElementById('ad-spotlight');
const adSpotlightTitleEl = document.getElementById('ad-spotlight-title');
const adSpotlightBodyEl = document.getElementById('ad-spotlight-body');
const adSpotlightPrimaryBtnEl = document.getElementById('ad-spotlight-primary-btn');
const contextPanelEl = document.getElementById('context-panel');
const timelinePanelEl = document.getElementById('timeline-panel');
const historyPanelEl = document.getElementById('history-panel');
const ownerPinInputEl = document.getElementById('owner-pin-input');
const ownerUnlockBtnEl = document.getElementById('owner-unlock-btn');
const scannerCodeEl = document.getElementById('scanner-code');
const scannerCodeTypeEl = document.getElementById('scanner-code-type');
const scannerSerialEl = document.getElementById('scanner-serial');
const scannerManufacturerEl = document.getElementById('scanner-manufacturer');
const scannerModelEl = document.getElementById('scanner-model');
const scannerLocationEl = document.getElementById('scanner-location');
const scannerNotesEl = document.getElementById('scanner-notes');
const scannerStatusEl = document.getElementById('scanner-status');
const scannerRecordsBodyEl = document.getElementById('scanner-records-body');
const scannerCameraEl = document.getElementById('scanner-camera');
const setupCustomerNameEl = document.getElementById('setup-customer-name');
const setupCustomerEmailEl = document.getElementById('setup-customer-email');
const setupCompanyNameEl = document.getElementById('setup-company-name');
const setupPhoneEl = document.getElementById('setup-phone');
const setupIndustryEl = document.getElementById('setup-industry');
const setupCurrentToolsEl = document.getElementById('setup-current-tools');
const setupInternetUrlEl = document.getElementById('setup-internet-url');
const setupSubscriptionIdEl = document.getElementById('setup-subscription-id');
const setupSystemGoalEl = document.getElementById('setup-system-goal');
const setupDatabaseNotesEl = document.getElementById('setup-database-notes');
const setupCustomizationEl = document.getElementById('setup-customization');
const setupSubmitBtnEl = document.getElementById('setup-submit-btn');
const setupStatusEl = document.getElementById('setup-status');
const setupApprovalIdEl = document.getElementById('setup-approval-id');
const setupApproverEl = document.getElementById('setup-approver');
const setupApprovalNotesEl = document.getElementById('setup-approval-notes');
const setupApproveBtnEl = document.getElementById('setup-approve-btn');
const setupQueueStatusEl = document.getElementById('setup-queue-status');
const setupQueueBodyEl = document.getElementById('setup-queue-body');
const amaraAnswerQuestionEl = document.getElementById('amara-answer-question');
const amaraAnswerSourcesEl = document.getElementById('amara-answer-sources');
const amaraAnswerSearchEl = document.getElementById('amara-answer-search');
const amaraAnswerStatusEl = document.getElementById('amara-answer-status');
const amaraAnswerOutputEl = document.getElementById('amara-answer-output');
const amaraControlPanelEl = document.getElementById('amara-control-panel');
const connectedAppNameEl = document.getElementById('connected-app-name');
const connectedAppUrlEl = document.getElementById('connected-app-url');
const connectedAppScopeEl = document.getElementById('connected-app-scope');
const controlChangeSummaryEl = document.getElementById('control-change-summary');
const controlPermissionGrantedEl = document.getElementById('control-permission-granted');
const controlActionEl = document.getElementById('control-action');
const controlActionPermissionEl = document.getElementById('control-action-permission');
const controlActionOutputEl = document.getElementById('control-action-output');
const coderModeEl = document.getElementById('coder-mode');
const coderPermissionEl = document.getElementById('coder-permission');
const coderTaskEl = document.getElementById('coder-task');
const coderTargetFilesEl = document.getElementById('coder-target-files');
const coderStatusEl = document.getElementById('coder-status');
const coderOutputEl = document.getElementById('coder-output');
const coderDoTaskMainBtnEl = document.getElementById('coder-do-task-main');
const amaraControlStatusEl = document.getElementById('amara-control-status');
const connectedAppsBodyEl = document.getElementById('connected-apps-body');
let humanFeedStream = null;
let aiHumanConfig = null;
let speakingUtt = null;
let avatarEmotion = 'neutral';
let avatarEmotionIntensity = 0.5;
let avatarThinking = false;
let latestState = null;
let lastCoderSuggestion = null;
let latestProviderStatus = null;
let lastOutsideAdData = null;
let lastFieldProRequestData = null;
let voiceHintFromConfig = '';
const healthEvents = [];
let subscriptionPlans = [];
let selectedPlanId = 'starter';
let subscriptionTrialDays = 14;
let paymentConfig = { provider: 'mock', stripe_configured: false };
let ownerAuthorized = false;
let ownerLoginEnabled = true;
let ownerSessionExpiresAt = 0;
let ownerSessionTimerId = null;
let deferredInstallPrompt = null;
let adSpotlightIndex = 0;
let adSpotlightTimerId = null;
let adSpotlightViewerKey = '';
let adSpotlightItemsActive = [];
let fieldProPromoVideoIndex = 0;
let promoVideoUrlFromConfig = '';
let scannerStream = null;
let latestNextCourse = [];

const FIELDPRO_PROMO_VIDEO_SOURCES = [
  'https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4'
];
const sparkSeries = {
  provider: [40, 52, 48, 56, 62, 58, 66, 63, 70, 74],
  turns: [20, 24, 28, 31, 35, 40, 44, 47, 52, 58],
  health: [64, 68, 66, 70, 74, 72, 76, 78, 80, 82],
  confidence: [34, 38, 42, 45, 48, 52, 55, 58, 61, 64]
};
const sparkBoost = {
  provider: 0,
  turns: 0,
  health: 0,
  confidence: 0
};
let sparkDecayTimer = null;
const SPARK_RISE_FACTOR = 0.56;
const SPARK_SETTLE_FACTOR = 0.16;
const SPARK_BOOST_DECAY_POS = 0.76;
const SPARK_BOOST_DECAY_NEG = 0.72;
const SPARK_TICK_MS = 4500;
const AD_SPOTLIGHT_ROTATE_MS = 12000;

const AD_SPOTLIGHT_ITEMS_BASIC = [
  {
    title: 'Advertisement: Amara + FieldPro',
    body: 'Launch faster incident response and delivery-ready field workflows with Amara Live and FieldPro.'
  },
  {
    title: 'Advertisement: Start with Basic + Grow',
    body: 'Run daily troubleshooting and status updates now, then upgrade to FieldPro-ready workflows when your team scales.'
  },
  {
    title: 'Advertisement: Purchase FieldPro Cover',
    body: 'Activate monthly FieldPro coverage to unlock deployment playbooks and priority delivery orchestration.'
  }
];

const AD_SPOTLIGHT_ITEMS_SUBSCRIBED = [
  {
    title: 'Advertisement: Subscriber Advantage',
    body: 'Your session has premium options enabled. Convert that momentum into full FieldPro deployment coverage.'
  },
  {
    title: 'Advertisement: Upgrade Team Operations',
    body: 'Move from ad-hoc updates to structured plans, customer-ready messages, and guided field execution.'
  },
  {
    title: 'Advertisement: Purchase FieldPro Cover',
    body: 'Activate monthly FieldPro coverage to unlock deployment playbooks and priority delivery orchestration.'
  }
];

const AD_SPOTLIGHT_ITEMS_OWNER = [
  {
    title: 'Advertisement: Owner Campaign Console',
    body: 'Promote Amara Live + FieldPro across major platforms directly from owner mode with operational control.'
  },
  {
    title: 'Advertisement: Promote FieldPro Purchase Paths',
    body: 'Drive qualified interest with messaging focused on incident readiness, delivery assurance, and measurable uptime impact.'
  },
  {
    title: 'Advertisement: Launch Multi-Channel Push',
    body: 'Generate and distribute a fresh campaign to LinkedIn, X, and email while tracking FieldPro delivery outcomes.'
  }
];

function getAdViewerKey() {
  if (getViewerMode() === 'owner') return 'owner';
  return isSubscribedSession() ? 'subscribed' : 'basic';
}

function getAdItemsForViewer(viewerKey) {
  if (viewerKey === 'owner') return AD_SPOTLIGHT_ITEMS_OWNER;
  if (viewerKey === 'subscribed') return AD_SPOTLIGHT_ITEMS_SUBSCRIBED;
  return AD_SPOTLIGHT_ITEMS_BASIC;
}

function applyAdSpotlightCta(viewerKey) {
  if (!adSpotlightPrimaryBtnEl) return;
  adSpotlightPrimaryBtnEl.textContent = viewerKey === 'owner'
    ? 'Launch Promotion Draft'
    : 'Claim FieldPro Offer';
}

function refreshAdSpotlightForViewer(resetIndex = false) {
  if (!adSpotlightTitleEl || !adSpotlightBodyEl) return;
  const viewerKey = getAdViewerKey();
  adSpotlightItemsActive = getAdItemsForViewer(viewerKey);
  if (!adSpotlightItemsActive.length) return;

  if (resetIndex || adSpotlightIndex >= adSpotlightItemsActive.length) {
    adSpotlightIndex = 0;
  }

  const item = adSpotlightItemsActive[adSpotlightIndex];
  adSpotlightTitleEl.textContent = item.title;
  adSpotlightBodyEl.textContent = item.body;
  applyAdSpotlightCta(viewerKey);
}

function runAdSpotlightPrimaryAction() {
  const viewerKey = getAdViewerKey();
  if (viewerKey === 'owner') {
    if (outsideChannelEl) {
      outsideChannelEl.value = 'linkedin';
    }
    if (outsideAudienceEl) {
      outsideAudienceEl.value = 'operations leaders and field managers';
    }
    setPrompt('Create a high-conversion LinkedIn ad promoting Amara Live + FieldPro with a strong demo CTA.');
    generateOutsideAd();
    return;
  }
  startFieldProPurchase();
}

function rotateAdSpotlight(manual = false) {
  if (!adSpotlightItemsActive.length) {
    refreshAdSpotlightForViewer(true);
    if (!adSpotlightItemsActive.length) return;
  }
  adSpotlightIndex = (adSpotlightIndex + 1) % adSpotlightItemsActive.length;
  const item = adSpotlightItemsActive[adSpotlightIndex];
  if (adSpotlightTitleEl) adSpotlightTitleEl.textContent = item.title;
  if (adSpotlightBodyEl) adSpotlightBodyEl.textContent = item.body;
  if (manual) {
    pushHealthEvent('Advertisement rotated', nowLabel());
  }
}

function startAdSpotlightAutoRotate() {
  if (!adSpotlightEl || adSpotlightTimerId) return;
  adSpotlightTimerId = window.setInterval(() => rotateAdSpotlight(false), AD_SPOTLIGHT_ROTATE_MS);
}

function getFieldProPromoVideoSources() {
  const sources = [];
  if (promoVideoUrlFromConfig) {
    sources.push(promoVideoUrlFromConfig);
  }
  FIELDPRO_PROMO_VIDEO_SOURCES.forEach((src) => {
    if (src && !sources.includes(src)) sources.push(src);
  });
  return sources;
}

function loadFieldProPromoVideo(index = 0) {
  const sources = getFieldProPromoVideoSources();
  if (!fieldProPromoVideoEl) return;
  if (index >= sources.length) {
    if (fieldProVideoStatusEl) {
      fieldProVideoStatusEl.textContent = 'Promo video unavailable. Set AMARA_PROMO_VIDEO_PATH or AMARA_PROMO_VIDEO_URL to use your branded reel.';
    }
    return;
  }

  fieldProPromoVideoIndex = index;
  const src = sources[index];
  fieldProPromoVideoEl.src = src;
  fieldProPromoVideoEl.load();
  fieldProPromoVideoEl.onloadeddata = () => {
    if (fieldProVideoStatusEl) {
      fieldProVideoStatusEl.textContent = 'FieldPro + Amara promo reel is live.';
    }
    fieldProPromoVideoEl.play().catch(() => {});
  };
  fieldProPromoVideoEl.onerror = () => {
    loadFieldProPromoVideo(index + 1);
  };
}

function restartFieldProPromoVideo() {
  if (!fieldProPromoVideoEl) return;
  fieldProPromoVideoEl.currentTime = 0;
  fieldProPromoVideoEl.play().catch(() => {});
}

function getOwnerSessionToken() {
  return localStorage.getItem('amara_owner_session') || '';
}

function getOwnerSessionExpiresAt() {
  const raw = localStorage.getItem('amara_owner_expires_at') || '';
  const ts = Number(raw);
  return Number.isFinite(ts) ? ts : 0;
}

function setOwnerSessionExpiresAt(value) {
  const ts = Number(value || 0);
  if (Number.isFinite(ts) && ts > 0) {
    localStorage.setItem('amara_owner_expires_at', String(ts));
    ownerSessionExpiresAt = ts;
    return;
  }
  localStorage.removeItem('amara_owner_expires_at');
  ownerSessionExpiresAt = 0;
}

function ownerHeaders() {
  const token = getOwnerSessionToken();
  return token ? { 'x-owner-session': token } : {};
}

function formatDuration(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds || 0)));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const hh = String(h).padStart(2, '0');
  const mm = String(m).padStart(2, '0');
  const ss = String(s).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

function stopOwnerSessionTimer() {
  if (!ownerSessionTimerId) return;
  window.clearInterval(ownerSessionTimerId);
  ownerSessionTimerId = null;
}

function updateOwnerSessionStatus() {
  if (!ownerSessionStatusEl) return;
  if (!ownerAuthorized) {
    ownerSessionStatusEl.textContent = 'Owner session: locked';
    return;
  }

  const expiresAt = ownerSessionExpiresAt || getOwnerSessionExpiresAt();
  if (!expiresAt) {
    ownerSessionStatusEl.textContent = 'Owner session: active';
    return;
  }

  const remaining = Math.floor((expiresAt - Date.now()) / 1000);
  if (remaining <= 0) {
    handleOwnerAuthFailure('Owner session expired. Unlock owner mode again.');
    ownerSessionStatusEl.textContent = 'Owner session: expired';
    stopOwnerSessionTimer();
    return;
  }

  ownerSessionStatusEl.textContent = `Owner session expires in ${formatDuration(remaining)}`;
}

function ensureOwnerSessionTimer() {
  stopOwnerSessionTimer();
  if (!ownerAuthorized) {
    updateOwnerSessionStatus();
    return;
  }
  updateOwnerSessionStatus();
  ownerSessionTimerId = window.setInterval(updateOwnerSessionStatus, 1000);
}

function handleOwnerAuthFailure(detail) {
  ownerAuthorized = false;
  localStorage.removeItem('amara_owner_session');
  localStorage.removeItem('amara_owner_expires_at');
  ownerSessionExpiresAt = 0;
  stopOwnerSessionTimer();
  applyViewerMode();
  if (basicAccessNoteEl) {
    basicAccessNoteEl.textContent = detail || 'Owner session required. Unlock owner mode again.';
  }
  updateOwnerSessionStatus();
}

async function refreshOwnerAuthorization() {
  const token = getOwnerSessionToken();
  if (!token) {
    ownerAuthorized = false;
    ownerSessionExpiresAt = 0;
    localStorage.removeItem('amara_owner_expires_at');
    stopOwnerSessionTimer();
    updateOwnerSessionStatus();
    return false;
  }

  try {
    const res = await fetch('/owner/session/verify', {
      headers: ownerHeaders()
    });
    const data = await res.json();
    ownerAuthorized = !!(res.ok && data && data.owner);
    if (!ownerAuthorized) {
      localStorage.removeItem('amara_owner_session');
      localStorage.removeItem('amara_owner_expires_at');
      ownerSessionExpiresAt = 0;
      stopOwnerSessionTimer();
    } else {
      const expiry = getOwnerSessionExpiresAt();
      if (expiry > Date.now()) {
        ownerSessionExpiresAt = expiry;
        ensureOwnerSessionTimer();
      }
    }
  } catch (error) {
    ownerAuthorized = false;
    stopOwnerSessionTimer();
  }

  updateOwnerSessionStatus();

  return ownerAuthorized;
}

function getViewerMode() {
  return ownerAuthorized ? 'owner' : 'basic';
}

function isSubscribedSession() {
  return localStorage.getItem('amara_subscribed_mode') === '1';
}

function setSubscriptionMode(value) {
  localStorage.setItem('amara_subscribed_mode', value ? '1' : '0');
  applyViewerMode();
}

async function startFieldProPurchase() {
  if (!subscriptionEmailEl || !subscriptionStatusEl) return;
  if (!subscriptionEmailEl.value.trim()) {
    subscriptionStatusEl.className = 'subscription-status bad';
    subscriptionStatusEl.textContent = 'Enter your work email first, then tap Purchase FieldPro Cover.';
    subscriptionEmailEl.focus();
    return;
  }

  selectPlan('team');
  if (billingCycleEl) {
    billingCycleEl.value = 'monthly';
    renderPricingPlans();
  }
  subscriptionStatusEl.className = 'subscription-status ok';
  subscriptionStatusEl.textContent = 'Preparing FieldPro purchase checkout...';
  await createCheckoutFromForm();
}

async function unlockOwnerMode() {
  if (!ownerLoginEnabled) {
    if (basicAccessNoteEl) {
      basicAccessNoteEl.textContent = 'Owner login is not enabled on this server.';
    }
    return;
  }

  const pin = ownerPinInputEl && ownerPinInputEl.value ? ownerPinInputEl.value.trim() : '';
  if (!pin) {
    if (basicAccessNoteEl) {
      basicAccessNoteEl.textContent = 'Enter your owner PIN to unlock owner mode.';
    }
    return;
  }

  if (ownerUnlockBtnEl) {
    ownerUnlockBtnEl.disabled = true;
    ownerUnlockBtnEl.textContent = 'Unlocking...';
  }

  try {
    const res = await fetch('/owner/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pin })
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error((data && data.detail) ? data.detail : 'Owner unlock failed.');
    }
    localStorage.setItem('amara_owner_session', data.owner_session || '');
    const expiresIn = Number(data.expires_in_seconds || 0);
    const fallbackExpiry = Date.now() + (expiresIn > 0 ? expiresIn * 1000 : 0);
    let parsedExpiry = Date.parse(String(data.expires_at || ''));
    if (!Number.isFinite(parsedExpiry) || parsedExpiry <= 0) {
      parsedExpiry = fallbackExpiry;
    }
    setOwnerSessionExpiresAt(parsedExpiry);
    ownerAuthorized = true;
    if (ownerPinInputEl) ownerPinInputEl.value = '';
    applyViewerMode();
    await loadConnectedApps();
    await loadCustomerSetupQueue();
    ensureOwnerSessionTimer();
    pushHealthEvent('Owner mode unlocked', nowLabel());
  } catch (error) {
    ownerAuthorized = false;
    localStorage.removeItem('amara_owner_session');
    localStorage.removeItem('amara_owner_expires_at');
    ownerSessionExpiresAt = 0;
    stopOwnerSessionTimer();
    if (basicAccessNoteEl) {
      basicAccessNoteEl.textContent = 'Owner unlock failed: ' + error.message;
    }
    updateOwnerSessionStatus();
  } finally {
    if (ownerUnlockBtnEl) {
      ownerUnlockBtnEl.disabled = false;
      ownerUnlockBtnEl.textContent = 'Owner Unlock';
    }
  }
}

async function lockOwnerMode() {
  const token = getOwnerSessionToken();
  if (token) {
    try {
      await fetch('/owner/session/logout', {
        method: 'POST',
        headers: ownerHeaders()
      });
    } catch (error) {
      // Ignore logout transport failures and clear local session anyway.
    }
  }
  localStorage.removeItem('amara_owner_session');
  localStorage.removeItem('amara_owner_expires_at');
  ownerAuthorized = false;
  ownerSessionExpiresAt = 0;
  stopOwnerSessionTimer();
  applyViewerMode();
  renderConnectedApps([]);
  updateOwnerSessionStatus();
  pushHealthEvent('Owner mode locked', nowLabel());
}

function showOwnerLane() {
  if (basicAccessBoxEl) basicAccessBoxEl.style.display = '';
  if (basicAccessNoteEl) basicAccessNoteEl.textContent = 'Owner lane opened. Enter owner PIN to control connected apps.';
  if (ownerPinInputEl) ownerPinInputEl.focus();
}

function hideOwnerLane() {
  if (ownerAuthorized) return;
  if (basicAccessBoxEl) basicAccessBoxEl.style.display = 'none';
  if (basicAccessNoteEl) basicAccessNoteEl.textContent = 'Owner lane is separate from the user job workspace.';
}

function setPremiumChipVisibility(visible) {
  const chips = Array.from(document.querySelectorAll('.premium-chip'));
  chips.forEach((chip) => {
    chip.style.display = visible ? '' : 'none';
  });
}

function applyViewerMode() {
  const mode = getViewerMode();
  const ownerMode = mode === 'owner';
  const subscribed = isSubscribedSession();
  const premiumAllowed = ownerMode || subscribed;

  if (ownerPinInputEl) {
    ownerPinInputEl.disabled = !ownerLoginEnabled;
  }
  if (ownerUnlockBtnEl) {
    ownerUnlockBtnEl.disabled = !ownerLoginEnabled;
    ownerUnlockBtnEl.textContent = ownerLoginEnabled ? 'Owner Unlock' : 'Owner Login Disabled';
  }

  if (opsRailEl) {
    opsRailEl.style.display = ownerMode ? '' : 'none';
  }
  if (outsideAccessBoxEl) {
    outsideAccessBoxEl.style.display = ownerMode ? '' : 'none';
  }
  if (subscriptionAdminPanelEl) {
    subscriptionAdminPanelEl.style.display = ownerMode ? '' : 'none';
  }
  if (fieldProPurchaseCoverEl) {
    fieldProPurchaseCoverEl.style.display = ownerMode ? 'none' : '';
  }
  if (fieldProVideoPanelEl) {
    fieldProVideoPanelEl.style.display = ownerMode ? '' : '';
  }
  if (adSpotlightEl) {
    adSpotlightEl.style.display = '';
  }
  if (contextPanelEl) {
    contextPanelEl.style.display = '';
  }
  if (amaraControlPanelEl) {
    amaraControlPanelEl.style.display = ownerMode ? '' : 'none';
  }
  if (timelinePanelEl) {
    timelinePanelEl.style.display = '';
  }
  if (historyPanelEl) {
    historyPanelEl.style.display = '';
  }
  if (basicAccessBoxEl) {
    basicAccessBoxEl.style.display = ownerMode ? 'none' : basicAccessBoxEl.style.display;
  }
  if (basicAccessNoteEl) {
    basicAccessNoteEl.textContent = premiumAllowed
      ? 'Extended tools are active for this session.'
      : (basicAccessNoteEl.textContent || 'Owner lane is separate from the user job workspace.');
  }
  updateOwnerSessionStatus();

  setPremiumChipVisibility(premiumAllowed);

  if (platformPromoCtaEl) {
    platformPromoCtaEl.style.display = premiumAllowed ? '' : 'none';
  }

  if (!ownerMode && sessionStateEl) {
    sessionStateEl.textContent = premiumAllowed
      ? 'State: basic user (extended tools enabled)'
      : 'State: basic user mode';
  }

  if (ownerMode && sessionStateEl) {
    sessionStateEl.textContent = 'State: owner mode';
  }

  if (!premiumAllowed && messageInput && !messageInput.value.trim()) {
    setPrompt('Explain how Amara helps a small field team work faster with clear next steps.');
  }

  const nextAdViewerKey = getAdViewerKey();
  const viewerChanged = adSpotlightViewerKey !== nextAdViewerKey;
  adSpotlightViewerKey = nextAdViewerKey;
  refreshAdSpotlightForViewer(viewerChanged);
}

function promoteFieldOpsPlatform(platform) {
  const channel = String(platform || '').toLowerCase();
  if (outsideChannelEl) {
    outsideChannelEl.value = channel;
  }
  const mode = getViewerMode();
  if (mode === 'owner' || isSubscribedSession()) {
    generateOutsideAd();
    return;
  }
  setPrompt(`Create a short ${channel} post that promotes FieldOps outcomes with Amara and includes a practical call to action.`);
}

function clampPercent(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 0;
  return Math.max(8, Math.min(95, Math.round(num)));
}

function pushSparkValue(metricName, value) {
  const series = sparkSeries[metricName];
  if (!series) return;
  series.push(clampPercent(value));
  if (series.length > 10) series.shift();
}

function renderSpark(el, values) {
  if (!el || !values || !values.length) return;
  el.innerHTML = values.map((value) => `<span style="height:${clampPercent(value)}%"></span>`).join('');
}

function renderAllSparks() {
  renderSpark(metricProviderSparkEl, sparkSeries.provider);
  renderSpark(metricTurnsSparkEl, sparkSeries.turns);
  renderSpark(metricHealthSparkEl, sparkSeries.health);
  renderSpark(metricConfidenceSparkEl, sparkSeries.confidence);
}

function getMetricSnapshot() {
  const turns = latestState && latestState.recent_history_count ? latestState.recent_history_count : 0;
  const confidenceRaw = latestState && latestState.last_intellectual_analysis && latestState.last_intellectual_analysis.confidence;
  const confidence = typeof confidenceRaw === 'number' ? Math.round(confidenceRaw * 100) : 50;
  const providerScore = latestProviderStatus && latestProviderStatus.provider
    ? (latestProviderStatus.provider === 'ollama'
      ? (latestProviderStatus.ollama_reachable ? 82 : 30)
      : latestProviderStatus.provider === 'openai'
        ? (latestProviderStatus.openai_configured ? 74 : 26)
        : latestProviderStatus.provider === 'auto'
          ? (latestProviderStatus.ollama_reachable ? 78 : (latestProviderStatus.openai_configured ? 60 : 24))
          : 44)
    : 50;
  const healthy = !!(latestProviderStatus && (
    latestProviderStatus.ollama_reachable || latestProviderStatus.openai_configured
  ));

  return {
    turns,
    confidence,
    providerScore,
    healthy,
    turnsScore: 20 + (turns * 8)
  };
}

function addSparkBoost(metricName, amount) {
  if (!(metricName in sparkBoost)) return;
  const next = (sparkBoost[metricName] || 0) + Number(amount || 0);
  sparkBoost[metricName] = Math.max(-42, Math.min(42, next));
}

function boostSparksForEvent(eventTitle) {
  const title = String(eventTitle || '').toLowerCase();

  if (title.includes('mode changed')) {
    addSparkBoost('provider', 22);
    addSparkBoost('health', 14);
    addSparkBoost('confidence', 10);
    return;
  }

  if (title.includes('request failed') || title.includes('unavailable') || title.includes('failed')) {
    addSparkBoost('provider', -18);
    addSparkBoost('health', -26);
    addSparkBoost('confidence', -18);
    return;
  }

  if (title.includes('message sent')) {
    addSparkBoost('turns', 14);
    addSparkBoost('confidence', 8);
    return;
  }

  if (title.includes('response received')) {
    addSparkBoost('confidence', 18);
    addSparkBoost('health', 8);
    return;
  }

  if (title.includes('chat reset')) {
    sparkBoost.turns = -22;
    sparkBoost.confidence = -12;
    addSparkBoost('health', -6);
    return;
  }

  if (title.includes('state refreshed')) {
    addSparkBoost('provider', 8);
    addSparkBoost('health', 6);
    return;
  }

  addSparkBoost('provider', 4);
}

function decaySparksStep() {
  const snapshot = getMetricSnapshot();

  Object.keys(sparkBoost).forEach((name) => {
    const base = sparkBoost[name] || 0;
    const decayed = base * (base >= 0 ? SPARK_BOOST_DECAY_POS : SPARK_BOOST_DECAY_NEG);
    sparkBoost[name] = Math.abs(decayed) < 0.5 ? 0 : decayed;
  });

  const targets = {
    provider: snapshot.providerScore + sparkBoost.provider,
    turns: snapshot.turnsScore + sparkBoost.turns,
    health: (snapshot.healthy ? 78 : 30) + sparkBoost.health,
    confidence: snapshot.confidence + sparkBoost.confidence
  };

  Object.keys(targets).forEach((name) => {
    const series = sparkSeries[name];
    if (!series || !series.length) return;
    const last = series[series.length - 1];
    const delta = targets[name] - last;
    const factor = delta >= 0 ? SPARK_RISE_FACTOR : SPARK_SETTLE_FACTOR;
    const next = last + (delta * factor);
    pushSparkValue(name, next);
  });

  renderAllSparks();
}

function ensureSparkDecayLoop() {
  if (sparkDecayTimer) return;
  sparkDecayTimer = window.setInterval(decaySparksStep, SPARK_TICK_MS);
}

function formatPrice(value) {
  const amount = Number(value || 0);
  return `$${amount}`;
}

function renderPricingPlans() {
  if (!pricingGridEl || !billingCycleEl || !subscriptionPlanEl) return;
  const cycle = billingCycleEl.value || 'monthly';

  if (!subscriptionPlans.length) {
    pricingGridEl.innerHTML = `
      <article class="plan-card">
        <h3 class="plan-tier">No plans loaded</h3>
        <p class="plan-price">$0</p>
        <p class="plan-meta">Unable to load plans from backend.</p>
      </article>
    `;
    return;
  }

  if (!subscriptionPlans.some((plan) => plan.id === selectedPlanId)) {
    selectedPlanId = subscriptionPlans[0].id;
  }

  pricingGridEl.innerHTML = subscriptionPlans.map((plan) => {
    const price = formatPrice(plan[cycle]);
    const activeClass = plan.id === selectedPlanId ? ' active' : '';
    const cadence = cycle === 'yearly' ? '/year' : '/month';
    return `
      <article class="plan-card${activeClass}">
        <h3 class="plan-tier">${plan.name}</h3>
        <p class="plan-price">${price}<span style="font-size:12px; color: var(--muted); margin-left:4px;">${cadence}</span></p>
        <p class="plan-meta">${plan.description || ''}</p>
        <button class="secondary" type="button" onclick="selectPlan('${plan.id}')">Choose ${plan.name}</button>
      </article>
    `;
  }).join('');

  subscriptionPlanEl.innerHTML = subscriptionPlans
    .map((plan) => `<option value="${plan.id}">${plan.name}</option>`)
    .join('');
  subscriptionPlanEl.value = selectedPlanId;
}

function selectPlan(planId) {
  selectedPlanId = String(planId || '').toLowerCase();
  if (subscriptionPlanEl) subscriptionPlanEl.value = selectedPlanId;
  renderPricingPlans();
}

async function loadSubscriptionPlans() {
  try {
    const [plansRes, trialRes] = await Promise.all([
      fetch('/subscriptions/plans'),
      fetch('/subscriptions/trial')
    ]);
    const data = await plansRes.json();
    const trialData = await trialRes.json();
    subscriptionPlans = Array.isArray(data.plans) ? data.plans : [];
    if (trialData && Number.isFinite(Number(trialData.trial_days))) {
      subscriptionTrialDays = Number(trialData.trial_days);
      if (subscriptionTrialEl) {
        const trialLabel = subscriptionTrialEl.closest('label');
        if (trialLabel) {
          trialLabel.lastChild.textContent = ` Start ${subscriptionTrialDays}-day free trial`;
        }
      }
    }
    renderPricingPlans();
  } catch (error) {
    if (subscriptionStatusEl) {
      subscriptionStatusEl.className = 'subscription-status bad';
      subscriptionStatusEl.textContent = 'Unable to load pricing plans right now.';
    }
    renderPricingPlans();
  }
}

async function loadPaymentsConfig() {
  try {
    const res = await fetch('/payments/config');
    const data = await res.json();
    paymentConfig = {
      provider: data && data.provider ? String(data.provider) : 'mock',
      stripe_configured: !!(data && data.stripe_configured)
    };
  } catch (error) {
    paymentConfig = { provider: 'mock', stripe_configured: false };
  }
}

function formatDateTime(value) {
  if (!value) return '-';
  try {
    return new Date(value).toLocaleString();
  } catch (_) {
    return String(value);
  }
}

function renderSubscriptionTimeline(items, subscriptionLabel) {
  if (!subscriptionTimelineEl) return;
  if (!Array.isArray(items) || !items.length) {
    subscriptionTimelineEl.innerHTML = `
      <div class="subscription-timeline-item">
        <p>No timeline events yet.</p>
        <p class="meta">${subscriptionLabel || 'Timeline: empty'}</p>
      </div>
    `;
    return;
  }

  subscriptionTimelineEl.innerHTML = items.map((item) => `
    <div class="subscription-timeline-item">
      <p><strong>${item.title || 'Event'}</strong></p>
      <p>${item.detail || ''}</p>
      <p class="meta">${formatDateTime(item.timestamp)} | ${item.source || 'system'}</p>
    </div>
  `).join('');
}

async function loadSubscriptionTimeline(subscriptionId) {
  if (!subscriptionTimelineEl) return;
  if (!ownerAuthorized) {
    renderSubscriptionTimeline([], 'Owner session required');
    return;
  }
  subscriptionTimelineEl.innerHTML = `
    <div class="subscription-timeline-item">
      <p>Loading timeline for #${subscriptionId}...</p>
      <p class="meta">Please wait</p>
    </div>
  `;

  try {
    const res = await fetch(`/subscriptions/${subscriptionId}/timeline`, {
      headers: ownerHeaders()
    });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error((data && data.detail) || 'Timeline unavailable');
    }
    const label = `${data.subscription.email} | ${String(data.subscription.plan).toUpperCase()} | ${data.subscription.status}`;
    renderSubscriptionTimeline(data.timeline || [], label);
  } catch (error) {
    renderSubscriptionTimeline([], `Timeline error: ${error.message}`);
  }
}

async function checkoutSubscription(subscriptionId) {
  if (!ownerAuthorized) {
    if (subscriptionStatusEl) {
      subscriptionStatusEl.className = 'subscription-status bad';
      subscriptionStatusEl.textContent = 'Owner session required for admin checkout.';
    }
    return;
  }
  try {
    const res = await fetch(`/subscriptions/admin?limit=200`, {
      headers: ownerHeaders()
    });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error((data && data.detail) || 'Unable to load subscriptions for checkout');
    }

    const item = Array.isArray(data.items)
      ? data.items.find((entry) => Number(entry.id) === Number(subscriptionId))
      : null;

    if (!item) {
      throw new Error(`Subscription #${subscriptionId} not found`);
    }

    const payload = {
      email: item.email,
      plan: item.plan,
      billing_cycle: item.billing_cycle,
      coupon_code: item.coupon_code || '',
      start_trial: Number(item.trial_days || 0) > 0
    };

    const checkoutRes = await fetch('/payments/checkout', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const checkoutData = await checkoutRes.json();

    if (!checkoutRes.ok) {
      throw new Error((checkoutData && checkoutData.detail) || 'Checkout creation failed');
    }

    if (checkoutData.checkout_url) {
      subscriptionStatusEl.className = 'subscription-status ok';
      subscriptionStatusEl.textContent = `Checkout created for #${checkoutData.subscription_id} via ${checkoutData.provider}. Opening checkout...`;
      window.open(checkoutData.checkout_url, '_blank');
    } else {
      subscriptionStatusEl.className = 'subscription-status ok';
      subscriptionStatusEl.textContent = checkoutData.message || `Subscription #${checkoutData.subscription_id} activated.`;
    }

    pushHealthEvent('Checkout created', nowLabel());
    await loadSubscriptionAdmin();
    await loadSubscriptionTimeline(checkoutData.subscription_id);
  } catch (error) {
    subscriptionStatusEl.className = 'subscription-status bad';
    subscriptionStatusEl.textContent = 'Checkout failed: ' + error.message;
  }
}

async function simulateWebhookPaid(subscriptionId) {
  try {
    const payload = {
      type: 'checkout.session.completed',
      data: {
        object: {
          id: 'simulated_session_' + String(subscriptionId),
          metadata: {
            subscription_id: String(subscriptionId)
          }
        }
      }
    };
    const res = await fetch('/payments/webhook', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error((data && data.detail) || 'Webhook simulation failed');
    }
    subscriptionStatusEl.className = 'subscription-status ok';
    subscriptionStatusEl.textContent = `Webhook simulated for subscription #${subscriptionId}.`;
    pushHealthEvent('Webhook applied', nowLabel());
    await loadSubscriptionAdmin();
    await loadSubscriptionTimeline(subscriptionId);
  } catch (error) {
    subscriptionStatusEl.className = 'subscription-status bad';
    subscriptionStatusEl.textContent = 'Webhook simulation failed: ' + error.message;
  }
}

function renderSubscriptionAdminRows(items) {
  if (!subscriptionAdminBodyEl) return;
  if (!Array.isArray(items) || !items.length) {
    subscriptionAdminBodyEl.innerHTML = `
      <tr>
        <td colspan="11" style="color: var(--muted);">No subscriptions found.</td>
      </tr>
    `;
    return;
  }

  subscriptionAdminBodyEl.innerHTML = items.map((item) => {
    const status = String(item.status || 'active').toLowerCase();
    const amount = Number(item.amount_usd || 0);
    const trialText = item.trial_days && Number(item.trial_days) > 0
      ? `${item.trial_days}d`
      : '-';
    const canCancel = status === 'active' || status === 'trialing' || status === 'pending_checkout';
    const statusClass = status === 'canceled'
      ? ' canceled'
      : (status === 'pending_checkout' ? ' pending' : '');
    const provider = item.payment_provider || 'local';
    const renewal = item.next_renewal_at ? formatDateTime(item.next_renewal_at) : '-';
    const actionBtns = [
      `<button class="secondary" type="button" onclick="loadSubscriptionTimeline(${item.id})">Timeline</button>`
    ];

    if (status === 'pending_checkout') {
      actionBtns.push(`<button class="secondary" type="button" onclick="simulateWebhookPaid(${item.id})">Simulate Paid</button>`);
    }

    if (status === 'active' || status === 'trialing' || status === 'pending_checkout') {
      actionBtns.push(`<button class="secondary" type="button" onclick="cancelSubscription(${item.id})">Cancel</button>`);
    }

    if (status === 'active' || status === 'trialing') {
      actionBtns.push(`<button class="secondary" type="button" onclick="checkoutSubscription(${item.id})">New Checkout</button>`);
    }

    return `
      <tr>
        <td>${item.id}</td>
        <td>${item.email || ''}</td>
        <td>${String(item.plan || '').toUpperCase()}</td>
        <td>${item.billing_cycle || ''}</td>
        <td><span class="subscription-pill${statusClass}">${status}</span></td>
        <td>$${amount}</td>
        <td>${item.coupon_code || '-'}</td>
        <td>${trialText}</td>
        <td>${provider}</td>
        <td>${renewal}</td>
        <td>${actionBtns.join(' ')}</td>
      </tr>
    `;
  }).join('');
}

function renderSubscriptionAdminSummary(summary) {
  if (!subscriptionAdminSummaryEl) return;
  if (!summary) {
    subscriptionAdminSummaryEl.textContent = 'Subscribers: unavailable';
    return;
  }
  const total = Number(summary.total_subscriptions || 0);
  const active = Number(summary.active_subscriptions || 0);
  const mrr = Number(summary.active_mrr_estimate_usd || 0);
  const trialing = Number(summary.trialing_subscriptions || 0);
  const pending = Number(summary.pending_checkout || 0);
  subscriptionAdminSummaryEl.textContent = `Subscribers: ${active} active / ${total} total | Trialing: ${trialing} | Pending checkout: ${pending} | MRR est: $${mrr}`;
}

async function loadSubscriptionAdmin(activeOnly = false) {
  if (!ownerAuthorized) {
    renderSubscriptionAdminRows([]);
    renderSubscriptionAdminSummary(null);
    return;
  }
  try {
    const res = await fetch(`/subscriptions/admin?active_only=${activeOnly ? 'true' : 'false'}&limit=25`, {
      headers: ownerHeaders()
    });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error((data && data.detail) || 'Admin subscriptions unavailable');
    }
    renderSubscriptionAdminRows(data.items || []);
    renderSubscriptionAdminSummary(data.summary || null);
  } catch (error) {
    renderSubscriptionAdminRows([]);
    renderSubscriptionAdminSummary(null);
    if (subscriptionStatusEl) {
      subscriptionStatusEl.className = 'subscription-status bad';
      subscriptionStatusEl.textContent = 'Admin data load failed: ' + error.message;
    }
  }
}

function exportSubscriptionsCsv() {
  if (!ownerAuthorized) {
    if (subscriptionStatusEl) {
      subscriptionStatusEl.className = 'subscription-status bad';
      subscriptionStatusEl.textContent = 'Owner session required for CSV export.';
    }
    return;
  }
  const token = encodeURIComponent(getOwnerSessionToken());
  window.location.href = `/subscriptions/admin/export.csv?owner_session_query=${token}`;
}

async function cancelSubscription(subscriptionId) {
  if (!ownerAuthorized) {
    if (subscriptionStatusEl) {
      subscriptionStatusEl.className = 'subscription-status bad';
      subscriptionStatusEl.textContent = 'Owner session required to cancel subscriptions.';
    }
    return;
  }
  const reason = window.prompt('Cancellation reason (optional):', '') || '';
  try {
    const res = await fetch(`/subscriptions/${subscriptionId}/cancel`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({ reason })
    });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error((data && data.detail) || 'Cancel failed');
    }
    if (subscriptionStatusEl) {
      subscriptionStatusEl.className = 'subscription-status ok';
      subscriptionStatusEl.textContent = `Canceled subscription #${subscriptionId}.`;
    }
    pushHealthEvent('Subscription canceled', nowLabel());
    await loadSubscriptionAdmin();
  } catch (error) {
    if (subscriptionStatusEl) {
      subscriptionStatusEl.className = 'subscription-status bad';
      subscriptionStatusEl.textContent = 'Cancel failed: ' + error.message;
    }
  }
}

async function createSubscription() {
  if (!subscriptionEmailEl || !subscriptionPlanEl || !billingCycleEl || !subscribeBtnEl || !subscriptionStatusEl) return;

  const email = subscriptionEmailEl.value.trim();
  const plan = subscriptionPlanEl.value;
  const billing_cycle = billingCycleEl.value;
  const coupon_code = subscriptionCouponEl ? subscriptionCouponEl.value.trim().toUpperCase() : '';
  const start_trial = !!(subscriptionTrialEl && subscriptionTrialEl.checked);

  if (!email) {
    subscriptionStatusEl.className = 'subscription-status bad';
    subscriptionStatusEl.textContent = 'Enter an email address to subscribe.';
    return;
  }

  subscribeBtnEl.disabled = true;
  subscribeBtnEl.textContent = 'Subscribing...';

  try {
    const res = await fetch('/subscriptions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, plan, billing_cycle, coupon_code, start_trial })
    });
    const data = await res.json();

    if (!res.ok) {
      subscriptionStatusEl.className = 'subscription-status bad';
      subscriptionStatusEl.textContent = data && data.detail ? data.detail : 'Subscription failed.';
      return;
    }

    subscriptionStatusEl.className = 'subscription-status ok';
    const couponLabel = data.coupon_code ? ` with ${data.coupon_code} (-${data.discount_percent}%)` : '';
    const trialLabel = data.trial_days > 0 ? ` Trial: ${data.trial_days} days.` : '';
    subscriptionStatusEl.textContent = `Subscribed: ${data.email} on ${String(data.plan).toUpperCase()} ${data.billing_cycle}${couponLabel}. Due today: $${data.amount_usd}.${trialLabel}`;
    pushHealthEvent('Subscription created', nowLabel());
    await loadSubscriptionAdmin();
  } catch (error) {
    subscriptionStatusEl.className = 'subscription-status bad';
    subscriptionStatusEl.textContent = 'Subscription request failed: ' + error.message;
  } finally {
    subscribeBtnEl.disabled = false;
    subscribeBtnEl.textContent = 'Subscribe';
  }
}

async function createCheckoutFromForm() {
  if (!subscriptionEmailEl || !subscriptionPlanEl || !billingCycleEl || !subscribeBtnEl || !subscriptionStatusEl) return;

  const email = subscriptionEmailEl.value.trim();
  const plan = subscriptionPlanEl.value;
  const billing_cycle = billingCycleEl.value;
  const coupon_code = subscriptionCouponEl ? subscriptionCouponEl.value.trim().toUpperCase() : '';
  const start_trial = !!(subscriptionTrialEl && subscriptionTrialEl.checked);

  if (!email) {
    subscriptionStatusEl.className = 'subscription-status bad';
    subscriptionStatusEl.textContent = 'Enter an email address to start checkout.';
    return;
  }

  subscribeBtnEl.disabled = true;
  subscribeBtnEl.textContent = 'Checkout...';

  try {
    const res = await fetch('/payments/checkout', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, plan, billing_cycle, coupon_code, start_trial })
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error((data && data.detail) || 'Checkout failed');
    }

    subscriptionStatusEl.className = 'subscription-status ok';
    subscriptionStatusEl.textContent = data.message || `Checkout started for subscription #${data.subscription_id}.`;

    if (data.checkout_url) {
      window.open(data.checkout_url, '_blank');
    }

    pushHealthEvent('Checkout created', nowLabel());
    await loadSubscriptionAdmin();
    await loadSubscriptionTimeline(data.subscription_id);
  } catch (error) {
    subscriptionStatusEl.className = 'subscription-status bad';
    subscriptionStatusEl.textContent = 'Checkout request failed: ' + error.message;
  } finally {
    subscribeBtnEl.disabled = false;
    subscribeBtnEl.textContent = 'Subscribe';
  }
}

function nowLabel() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function pushHealthEvent(title, meta) {
  healthEvents.unshift({ title, meta: meta || nowLabel(), ts: Date.now() });
  if (healthEvents.length > 8) healthEvents.length = 8;
  boostSparksForEvent(title);
  renderAllSparks();
  renderHealthTimeline();
}

function renderHealthTimeline() {
  if (!healthTimelineEl) return;
  if (!healthEvents.length) {
    healthTimelineEl.innerHTML = `
      <div class="timeline-item">
        <span class="timeline-dot"></span>
        <div class="timeline-body">
          <p class="timeline-title">Timeline initialized</p>
          <p class="timeline-meta">Waiting for new events...</p>
        </div>
      </div>
    `;
    return;
  }

  healthTimelineEl.innerHTML = healthEvents.map((event) => `
    <div class="timeline-item">
      <span class="timeline-dot"></span>
      <div class="timeline-body">
        <p class="timeline-title">${event.title}</p>
        <p class="timeline-meta">${event.meta}</p>
      </div>
    </div>
  `).join('');
}

function syncRailMeta() {
  if (!railMetaEl) return;
  const mode = (latestProviderStatus && latestProviderStatus.provider)
    ? String(latestProviderStatus.provider).toUpperCase()
    : 'UNKNOWN';
  const health = (latestProviderStatus && latestProviderStatus.ollama_reachable) || (latestProviderStatus && latestProviderStatus.openai_configured)
    ? 'stable'
    : 'degraded';
  const turns = latestState && latestState.recent_history_count ? latestState.recent_history_count : 0;
  railMetaEl.innerHTML = `
    Sync: ${nowLabel()}<br />
    Health: ${health}<br />
    Mode: ${mode}<br />
    Turns: ${turns}
  `;
}

function updateDashboardMetrics() {
  const snapshot = getMetricSnapshot();

  if (metricProviderEl) {
    const provider = latestProviderStatus && latestProviderStatus.provider
      ? String(latestProviderStatus.provider).toUpperCase()
      : 'AUTO';
    metricProviderEl.textContent = provider;
  }

  if (metricTurnsEl) {
    metricTurnsEl.textContent = String(snapshot.turns);
    pushSparkValue('turns', snapshot.turnsScore + sparkBoost.turns);
  }

  if (metricHealthEl) {
    metricHealthEl.textContent = snapshot.healthy ? 'Stable' : 'Watch';
    pushSparkValue('health', (snapshot.healthy ? 82 : 34) + sparkBoost.health);
  }

  if (metricConfidenceEl) {
    metricConfidenceEl.textContent = `${snapshot.confidence}%`;
    pushSparkValue('confidence', snapshot.confidence + sparkBoost.confidence);
  }

  pushSparkValue('provider', snapshot.providerScore + sparkBoost.provider);

  syncRailMeta();
  renderAllSparks();
}

function scrollToSection(id) {
  const target = document.getElementById(id);
  if (!target) return;
  target.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

const USER_PAGES = new Set(['dashboard', 'scanner', 'command', 'design', 'next', 'response', 'context', 'timeline', 'history']);
const WORKSPACE_PAGES = new Set(['command', 'design', 'next', 'response', 'context', 'timeline', 'history']);

function currentUserPageFromHash() {
  const hash = String(window.location.hash || '');
  const raw = (hash.startsWith('#/') ? hash.slice(2) : hash.startsWith('#') ? hash.slice(1) : hash).trim().toLowerCase();
  return USER_PAGES.has(raw) ? raw : 'dashboard';
}

function navigateUserPage(page) {
  const nextPage = USER_PAGES.has(page) ? page : 'dashboard';
  window.location.hash = nextPage;
  applyUserPage(nextPage);
}

function applyUserPage(page = currentUserPageFromHash()) {
  const activePage = USER_PAGES.has(page) ? page : 'dashboard';
  document.querySelectorAll('[data-user-page]').forEach((el) => {
    el.classList.toggle('user-page-hidden', el.dataset.userPage !== activePage);
  });
  const toolbar = document.getElementById('user-page-toolbar');
  if (toolbar) toolbar.style.display = activePage === 'dashboard' ? 'none' : '';
  const workspaceShell = document.getElementById('user-workspace-shell');
  if (workspaceShell) workspaceShell.style.display = WORKSPACE_PAGES.has(activePage) ? '' : 'none';
  document.querySelectorAll('[data-page-card]').forEach((card) => {
    card.classList.toggle('active', card.dataset.pageCard === activePage);
  });
  const target = activePage === 'dashboard' ? document.getElementById('user-dashboard') : document.querySelector(`[data-user-page="${activePage}"]`);
  if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function applyCommandPalette() {
  if (!commandPaletteEl) return;
  const command = commandPaletteEl.value.trim().toLowerCase();
  if (!command) return;

  if (command === '/status') {
    pushHealthEvent('Command palette: refresh state', nowLabel());
    getState();
    return;
  }

  if (command === '/panelboard') {
    setPrompt('Help me troubleshoot panelboard PNL-001 that has no power.');
    pushHealthEvent('Prompt injected: panelboard', nowLabel());
    return;
  }

  if (command === '/meal') {
    setPrompt('Prepare a 10-minute lunch plan using what I already have, with a checklist and cleanup steps.');
    pushHealthEvent('Prompt injected: meal prep', nowLabel());
    return;
  }

  if (command === '/customer-update') {
    setPrompt('Draft a customer update for an outage investigation.');
    pushHealthEvent('Prompt injected: customer update', nowLabel());
    return;
  }

  if (command === '/checklist') {
    setPrompt('Give me a step-by-step field verification checklist.');
    pushHealthEvent('Prompt injected: checklist', nowLabel());
    return;
  }

  if (command === '/scan') {
    navigateUserPage('scanner');
    if (scannerCodeEl) scannerCodeEl.focus();
    pushHealthEvent('Scanner opened', nowLabel());
    return;
  }

  if (command === '/owner') {
    showOwnerLane();
    pushHealthEvent('Owner lane opened', nowLabel());
    return;
  }

  if (command === '/control') {
    if (!ownerAuthorized) {
      showOwnerLane();
      if (basicAccessNoteEl) basicAccessNoteEl.textContent = 'Owner unlock required for Amara Control Path.';
      pushHealthEvent('Control path blocked', 'owner unlock required');
      return;
    }
    scrollToSection('amara-control-panel');
    if (amaraAnswerQuestionEl) amaraAnswerQuestionEl.focus();
    pushHealthEvent('Amara control path opened', nowLabel());
    return;
  }

  if (command === '/coder') {
    if (!ownerAuthorized) {
      showOwnerLane();
      if (basicAccessNoteEl) basicAccessNoteEl.textContent = 'Owner unlock required for this protected tool.';
      pushHealthEvent('Owner protected tool blocked', 'owner unlock required');
      return;
    }
    scrollToSection('elite-coder-panel');
    if (coderTaskEl) coderTaskEl.focus();
    pushHealthEvent('Elite Coder Mode opened', nowLabel());
    return;
  }

  pushHealthEvent('Unknown command', `${command} at ${nowLabel()}`);
}

function scannerHtml(value) {
  return String(value || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function setScannerStatus(message, good = true) {
  if (!scannerStatusEl) return;
  scannerStatusEl.className = good ? 'subscription-status good' : 'subscription-status bad';
  scannerStatusEl.textContent = message;
}

function readScannerPayload() {
  return {
    code: scannerCodeEl ? scannerCodeEl.value.trim() : '',
    code_type: scannerCodeTypeEl ? scannerCodeTypeEl.value : 'qr',
    serial_number: scannerSerialEl ? scannerSerialEl.value.trim() : '',
    manufacturer: scannerManufacturerEl ? scannerManufacturerEl.value.trim() : '',
    model: scannerModelEl ? scannerModelEl.value.trim() : '',
    location: scannerLocationEl ? scannerLocationEl.value.trim() : '',
    notes: scannerNotesEl ? scannerNotesEl.value.trim() : '',
    source: 'web',
    user_id: 'web'
  };
}

function fillScannerForm(record) {
  if (!record) return;
  if (scannerCodeEl) scannerCodeEl.value = record.code || record.code_key || '';
  if (scannerCodeTypeEl) scannerCodeTypeEl.value = record.code_type || 'qr';
  if (scannerSerialEl) scannerSerialEl.value = record.serial_number || '';
  if (scannerManufacturerEl) scannerManufacturerEl.value = record.manufacturer || '';
  if (scannerModelEl) scannerModelEl.value = record.model || '';
  if (scannerLocationEl) scannerLocationEl.value = record.location || '';
  if (scannerNotesEl) scannerNotesEl.value = record.notes || '';
}

function renderScannerRecords(records) {
  if (!scannerRecordsBodyEl) return;
  if (!records || !records.length) {
    scannerRecordsBodyEl.innerHTML = '<tr><td colspan="8" style="color: var(--muted);">No scanner records yet.</td></tr>';
    return;
  }
  scannerRecordsBodyEl.innerHTML = records.map((record) => `
    <tr onclick="fillScannerForm(${scannerHtml(JSON.stringify(record))})">
      <td>${scannerHtml(record.code || record.code_key)}</td>
      <td>${scannerHtml(record.code_type)}</td>
      <td>${scannerHtml(record.serial_number)}</td>
      <td>${scannerHtml(record.manufacturer)}</td>
      <td>${scannerHtml(record.model)}</td>
      <td>${scannerHtml(record.location)}</td>
      <td>${scannerHtml(record.scan_count)}</td>
      <td>${scannerHtml(formatDateTime(record.updated_at))}</td>
    </tr>
  `).join('');
}

async function loadScannerRecords(query = '') {
  if (!scannerRecordsBodyEl) return;
  try {
    const params = new URLSearchParams({ limit: '50' });
    if (query) params.set('query', query);
    const res = await fetch(`/scanner/records?${params.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Unable to load scanner database.');
    renderScannerRecords(Array.isArray(data.records) ? data.records : []);
    setScannerStatus('Scanner database synced.');
  } catch (error) {
    setScannerStatus(error.message || 'Unable to load scanner database.', false);
  }
}

async function saveScannerRecord() {
  const payload = readScannerPayload();
  if (!payload.code && !payload.serial_number) {
    setScannerStatus('Enter or scan a QR code or serial number.', false);
    return;
  }
  try {
    const res = await fetch('/scanner/records', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Unable to save scanner record.');
    fillScannerForm(data.record);
    await loadScannerRecords();
    pushHealthEvent('Scanner record saved', nowLabel());
  } catch (error) {
    setScannerStatus(error.message || 'Unable to save scanner record.', false);
  }
}

async function lookupScannerRecord() {
  const payload = readScannerPayload();
  const key = payload.code || payload.serial_number;
  if (!key) {
    setScannerStatus('Enter a QR code or serial number to look up.', false);
    return;
  }
  try {
    const res = await fetch(`/scanner/records/${encodeURIComponent(key)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Record not found.');
    fillScannerForm(data.record);
    renderScannerRecords([data.record]);
    setScannerStatus('Scanner record found.');
    pushHealthEvent('Scanner lookup complete', nowLabel());
  } catch (error) {
    await loadScannerRecords(key);
    setScannerStatus(error.message || 'Record not found.', false);
  }
}

async function startScannerCamera() {
  if (!scannerCameraEl) return;
  if (!('BarcodeDetector' in window)) {
    setScannerStatus('Camera barcode detection is not available in this browser. Manual entry is ready.', false);
    return;
  }
  try {
    if (!scannerStream) {
      scannerStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      scannerCameraEl.srcObject = scannerStream;
      scannerCameraEl.style.display = '';
      await scannerCameraEl.play();
    }
    const detector = new BarcodeDetector({ formats: ['qr_code', 'code_128', 'code_39', 'ean_13', 'upc_a'] });
    setScannerStatus('Camera scanner active. Hold a code in view.');
    const scanFrame = async () => {
      if (!scannerCameraEl || scannerCameraEl.paused || scannerCameraEl.ended) return;
      const codes = await detector.detect(scannerCameraEl);
      if (codes && codes.length) {
        const value = codes[0].rawValue || '';
        if (scannerCodeEl) scannerCodeEl.value = value;
        if (scannerCodeTypeEl) scannerCodeTypeEl.value = value.length > 20 ? 'qr' : 'barcode';
        setScannerStatus('Code captured. Add details or save the scan.');
        return;
      }
      window.requestAnimationFrame(scanFrame);
    };
    window.requestAnimationFrame(scanFrame);
  } catch (error) {
    setScannerStatus(error.message || 'Unable to open camera scanner.', false);
  }
}

function setSetupStatus(message, good = true) {
  if (!setupStatusEl) return;
  setupStatusEl.className = good ? 'subscription-status good' : 'subscription-status bad';
  setupStatusEl.textContent = message;
}

function setSetupQueueStatus(message, good = true) {
  if (!setupQueueStatusEl) return;
  setupQueueStatusEl.className = good ? 'subscription-status good' : 'subscription-status bad';
  setupQueueStatusEl.textContent = message;
}

function readCustomerSetupPayload() {
  const subscriptionRaw = setupSubscriptionIdEl && setupSubscriptionIdEl.value ? setupSubscriptionIdEl.value.trim() : '';
  return {
    user_id: 'web',
    customer_name: setupCustomerNameEl ? setupCustomerNameEl.value.trim() : '',
    customer_email: setupCustomerEmailEl ? setupCustomerEmailEl.value.trim() : '',
    company_name: setupCompanyNameEl ? setupCompanyNameEl.value.trim() : '',
    phone: setupPhoneEl ? setupPhoneEl.value.trim() : '',
    industry: setupIndustryEl ? setupIndustryEl.value.trim() : '',
    current_tools: setupCurrentToolsEl ? setupCurrentToolsEl.value.trim() : '',
    internet_profile_url: setupInternetUrlEl ? setupInternetUrlEl.value.trim() : '',
    system_goal: setupSystemGoalEl ? setupSystemGoalEl.value.trim() : '',
    database_notes: setupDatabaseNotesEl ? setupDatabaseNotesEl.value.trim() : '',
    requested_customization: setupCustomizationEl ? setupCustomizationEl.value.trim() : '',
    payment_subscription_id: subscriptionRaw ? Number(subscriptionRaw) : null
  };
}

async function submitCustomerSetupRequest() {
  const payload = readCustomerSetupPayload();
  if (!payload.customer_name) {
    setSetupStatus('Enter the customer name first.', false);
    return;
  }
  if (payload.payment_subscription_id !== null && !Number.isFinite(payload.payment_subscription_id)) {
    setSetupStatus('Subscription ID must be a number.', false);
    return;
  }
  if (setupSubmitBtnEl) {
    setupSubmitBtnEl.disabled = true;
    setupSubmitBtnEl.textContent = 'Submitting...';
  }
  try {
    const res = await fetch('/customer/system-setup/request', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Customer setup request failed.');
    setSetupStatus(`Setup request #${data.request_id} saved. ${data.next_action}`);
    contextEl.textContent = JSON.stringify({ customer_system_setup: data }, null, 2);
    responseEl.textContent = `Customer setup data captured for ${payload.customer_name}. Status: ${data.status}.`;
    pushHealthEvent('Customer setup data saved', `request #${data.request_id}`);
    sessionStateEl.textContent = `State: setup data saved #${data.request_id}`;
    if (ownerAuthorized) await loadCustomerSetupQueue();
  } catch (error) {
    setSetupStatus(error.message || 'Customer setup request failed.', false);
    pushHealthEvent('Customer setup failed', nowLabel());
  } finally {
    if (setupSubmitBtnEl) {
      setupSubmitBtnEl.disabled = false;
      setupSubmitBtnEl.textContent = 'Submit Setup Data';
    }
  }
}

function activateCustomerSetupRequest(requestId) {
  const id = Number(requestId);
  if (!Number.isFinite(id) || id <= 0) return;
  if (setupApprovalIdEl) setupApprovalIdEl.value = String(id);
  sessionStateEl.textContent = `State: customer setup #${id} selected`;
}

async function loadCustomerSetupQueue() {
  if (!setupQueueBodyEl) return;
  if (!ownerAuthorized) {
    setupQueueBodyEl.innerHTML = '<tr><td colspan="7" style="color: var(--muted);">Owner session required for customer setup queue.</td></tr>';
    setSetupQueueStatus('Unlock owner mode to review and customize setup requests.', false);
    return;
  }
  setupQueueBodyEl.innerHTML = '<tr><td colspan="7" style="color: var(--muted);">Loading customer setup queue...</td></tr>';
  try {
    const res = await fetch('/customer/system-setup/history?status=all&limit=50', { headers: ownerHeaders() });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 403) handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      throw new Error(data && data.detail ? data.detail : 'Unable to load customer setup queue.');
    }
    const items = Array.isArray(data.items) ? data.items : [];
    if (!items.length) {
      setupQueueBodyEl.innerHTML = '<tr><td colspan="7" style="color: var(--muted);">No customer setup requests yet.</td></tr>';
    } else {
      setupQueueBodyEl.innerHTML = items.map((item) => {
        const updated = item.updated_at ? new Date(item.updated_at).toLocaleString() : '-';
        return `
          <tr>
            <td>${scannerHtml(item.id)}</td>
            <td>${scannerHtml(item.customer_name)}</td>
            <td>${scannerHtml(item.company_name || '-')}</td>
            <td>${scannerHtml(item.setup_status)}</td>
            <td>${item.payment_verified ? 'verified' : 'manual review'}</td>
            <td>${scannerHtml(updated)}</td>
            <td><button class="secondary" type="button" onclick="activateCustomerSetupRequest(${Number(item.id)})">Use</button></td>
          </tr>
        `;
      }).join('');
    }
    setSetupQueueStatus(`Customer setup queue loaded (${items.length} rows).`);
  } catch (error) {
    setupQueueBodyEl.innerHTML = `<tr><td colspan="7" style="color: var(--muted);">Setup queue load failed: ${scannerHtml(error.message)}</td></tr>`;
    setSetupQueueStatus(error.message || 'Unable to load setup queue.', false);
  }
}

async function approveCustomerSetupRequest() {
  if (!ownerAuthorized) {
    setSetupQueueStatus('Owner unlock required before approving setup customization.', false);
    return;
  }
  const requestId = setupApprovalIdEl && setupApprovalIdEl.value ? Number(setupApprovalIdEl.value.trim()) : 0;
  if (!Number.isFinite(requestId) || requestId <= 0) {
    setSetupQueueStatus('Select or enter a setup request ID first.', false);
    return;
  }
  if (setupApproveBtnEl) {
    setupApproveBtnEl.disabled = true;
    setupApproveBtnEl.textContent = 'Approving...';
  }
  try {
    const res = await fetch(`/customer/system-setup/${requestId}/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({
        approver_name: setupApproverEl && setupApproverEl.value ? setupApproverEl.value.trim() : 'owner',
        approve: true,
        customization_notes: setupApprovalNotesEl && setupApprovalNotesEl.value ? setupApprovalNotesEl.value.trim() : ''
      })
    });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 403) handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      throw new Error(data && data.detail ? data.detail : 'Setup approval failed.');
    }
    contextEl.textContent = JSON.stringify({ customer_system_setup_approval: data }, null, 2);
    responseEl.textContent = `Customer setup request #${requestId} approved for customization.`;
    setSetupQueueStatus(`Setup request #${requestId} approved for customization.`);
    pushHealthEvent('Customer setup approved', `request #${requestId}`);
    await loadCustomerSetupQueue();
  } catch (error) {
    setSetupQueueStatus(error.message || 'Setup approval failed.', false);
  } finally {
    if (setupApproveBtnEl) {
      setupApproveBtnEl.disabled = false;
      setupApproveBtnEl.textContent = 'Approve Customization';
    }
  }
}

function setAmaraAnswerStatus(message, good = true) {
  if (!amaraAnswerStatusEl) return;
  amaraAnswerStatusEl.className = good ? 'subscription-status good' : 'subscription-status bad';
  amaraAnswerStatusEl.textContent = message;
}

function setAmaraControlStatus(message, good = true) {
  if (!amaraControlStatusEl) return;
  amaraControlStatusEl.className = good ? 'subscription-status good' : 'subscription-status bad';
  amaraControlStatusEl.textContent = message;
}

function parseSourceUrls() {
  if (!amaraAnswerSourcesEl) return [];
  return amaraAnswerSourcesEl.value
    .split(/\\r?\\n/)
    .map((url) => url.trim())
    .filter(Boolean);
}

async function askInternetAnswer() {
  const question = amaraAnswerQuestionEl ? amaraAnswerQuestionEl.value.trim() : '';
  if (!question) {
    setAmaraAnswerStatus('Enter a question for Amara to verify.', false);
    return;
  }
  setAmaraAnswerStatus('Checking reachable sources...');
  try {
    const res = await fetch('/amara/internet-answer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        urls: parseSourceUrls(),
        search_web: amaraAnswerSearchEl ? amaraAnswerSearchEl.checked : true,
        user_id: 'web'
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Unable to generate factual answer.');
    if (amaraAnswerOutputEl) {
      const sourceList = (data.sources || [])
        .map((source) => `<li>${scannerHtml(source.ok ? 'checked' : 'unreachable')}: ${scannerHtml(source.url)}${source.error ? ` (${scannerHtml(source.error)})` : ''}</li>`)
        .join('');
      amaraAnswerOutputEl.style.display = '';
      amaraAnswerOutputEl.innerHTML = `<p>${scannerHtml(data.answer || '')}</p><p class="meta">Verified: ${data.verified ? 'yes' : 'no'}</p><ul>${sourceList}</ul>`;
    }
    setAmaraAnswerStatus(data.verified ? 'Factual answer generated from checked sources.' : 'No reachable sources verified this answer.', !!data.verified);
    pushHealthEvent('Internet answer generated', nowLabel());
  } catch (error) {
    setAmaraAnswerStatus(error.message || 'Unable to generate factual answer.', false);
  }
}

function renderConnectedApps(apps) {
  if (!connectedAppsBodyEl) return;
  if (!apps || !apps.length) {
    connectedAppsBodyEl.innerHTML = '<tr><td colspan="5" style="color: var(--muted);">No connected apps yet.</td></tr>';
    return;
  }
  connectedAppsBodyEl.innerHTML = apps.map((app) => `
    <tr>
      <td>${scannerHtml(app.app_name)}</td>
      <td>${scannerHtml(app.app_url || 'local/manual')}</td>
      <td>${scannerHtml(app.control_scope)}</td>
      <td>${scannerHtml(app.status)}</td>
      <td>${app.permission_required ? 'required' : 'not required'}</td>
    </tr>
  `).join('');
}

async function loadConnectedApps() {
  if (!connectedAppsBodyEl) return;
  if (!ownerAuthorized) {
    renderConnectedApps([]);
    setAmaraControlStatus('Owner unlock required for control info.', false);
    return;
  }
  try {
    const res = await fetch('/amara/control/apps', { headers: ownerHeaders() });
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Unable to load connected apps.');
    renderConnectedApps(Array.isArray(data.apps) ? data.apps : []);
    setAmaraControlStatus('Connected apps synced. Free operation; changes require permission.');
  } catch (error) {
    setAmaraControlStatus(error.message || 'Unable to load connected apps.', false);
  }
}

async function saveConnectedApp() {
  const appName = connectedAppNameEl ? connectedAppNameEl.value.trim() : '';
  if (!appName) {
    setAmaraControlStatus('Enter a connected app name.', false);
    return;
  }
  try {
    const res = await fetch('/amara/control/apps', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({
        app_name: appName,
        app_url: connectedAppUrlEl ? connectedAppUrlEl.value.trim() : '',
        control_scope: connectedAppScopeEl ? connectedAppScopeEl.value.trim() : 'read_status_prepare_changes',
        notes: 'Configured from Amara Control Path.',
        permission_required: true
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Unable to connect app.');
    await loadConnectedApps();
    setAmaraControlStatus(`${data.app.app_name} connected. Changes remain permission-based.`);
  } catch (error) {
    setAmaraControlStatus(error.message || 'Unable to connect app.', false);
  }
}

async function requestControlChange() {
  const changeSummary = controlChangeSummaryEl ? controlChangeSummaryEl.value.trim() : '';
  if (!changeSummary) {
    setAmaraControlStatus('Describe the change Amara should prepare.', false);
    return;
  }
  try {
    const res = await fetch('/amara/control/change-request', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({
        app_name: connectedAppNameEl ? connectedAppNameEl.value.trim() || 'FieldPro Elite' : 'FieldPro Elite',
        change_summary: changeSummary,
        permission_granted: controlPermissionGrantedEl ? controlPermissionGrantedEl.checked : false,
        requested_by: 'owner'
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Unable to log change request.');
    setAmaraControlStatus(data.message || 'Change request logged.', data.status === 'approved_logged');
    pushHealthEvent('Control change logged', data.status || nowLabel());
  } catch (error) {
    setAmaraControlStatus(error.message || 'Unable to log change request.', false);
  }
}

async function generateOutsideAd() {
  const channel = outsideChannelEl && outsideChannelEl.value ? outsideChannelEl.value : 'linkedin';
  const audience = outsideAudienceEl && outsideAudienceEl.value.trim()
    ? outsideAudienceEl.value.trim()
    : 'field technicians and operations managers';
  const objective = 'Promote Amara and FieldPro to external audiences';

  if (outsideAdsBtnEl) {
    outsideAdsBtnEl.disabled = true;
    outsideAdsBtnEl.textContent = 'Generating...';
  }

  setPrompt(`Create a public ${channel} ad for Amara and FieldPro aimed at ${audience}.`);

  try {
    pushHealthEvent('Outside ad requested', `${channel.toUpperCase()} at ${nowLabel()}`);
    const res = await fetch('/outside/advertise', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: 'web',
        channel,
        audience,
        objective,
        tone: 'confident and practical',
        cta: 'Book a live demo'
      })
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data && data.detail ? data.detail : 'Outside advertising request failed.');
    }

    lastOutsideAdData = data;

    responseEl.textContent = data.message || 'No advertising copy generated.';
    contextEl.textContent = JSON.stringify({
      outside_access: data.outside_access,
      channel: data.channel,
      audience: data.audience,
      objective: data.objective,
      ad_format: data.ad_format,
      emotional_context: data.emotional_context,
      intellectual_analysis: data.intellectual_analysis
    }, null, 2);

    renderIntelligence(`Outside ad ${channel}`, data.message || '', data.intellectual_analysis || {});
    latestState = {
      ...(latestState || {}),
      last_intellectual_analysis: data.intellectual_analysis || null,
      last_response: data.message || ''
    };
    updateDashboardMetrics();
    await speakAsAIHuman(data.message || '');
    await loadHistory();
    pushHealthEvent('Outside ad ready', nowLabel());
    sessionStateEl.textContent = `State: outside ad ready (${channel})`;
  } catch (error) {
    responseEl.textContent = 'Outside advertising failed: ' + error.message;
    renderIntelligence(`Outside ad ${channel}`, error.message || '', null);
    pushHealthEvent('Outside ad failed', nowLabel());
    sessionStateEl.textContent = 'State: outside ad error';
  } finally {
    if (outsideAdsBtnEl) {
      outsideAdsBtnEl.disabled = false;
      outsideAdsBtnEl.textContent = 'Advertise Amara + FieldPro';
    }
  }
}

async function sendOutsideAdDirect() {
  const channel = outsideChannelEl && outsideChannelEl.value ? outsideChannelEl.value : 'linkedin';
  const targetRaw = outsideSendTargetEl && outsideSendTargetEl.value ? outsideSendTargetEl.value.trim() : '';

  if (!lastOutsideAdData || !lastOutsideAdData.message) {
    responseEl.textContent = 'Generate an ad first, then send it directly.';
    sessionStateEl.textContent = 'State: send blocked (no draft)';
    return;
  }

  const recipients = [];
  let webhookUrl = '';

  if (targetRaw) {
    if (targetRaw.startsWith('http://') || targetRaw.startsWith('https://')) {
      webhookUrl = targetRaw;
    } else {
      targetRaw.split(',').forEach((item) => {
        const clean = item.trim();
        if (clean) recipients.push(clean);
      });
    }
  }

  if (outsideSendBtnEl) {
    outsideSendBtnEl.disabled = true;
    outsideSendBtnEl.textContent = 'Sending...';
  }

  try {
    pushHealthEvent('Direct send started', `${channel.toUpperCase()} at ${nowLabel()}`);
    const res = await fetch('/outside/send', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({
        user_id: 'web',
        channel,
        message: lastOutsideAdData.message,
        subject: lastOutsideAdData.ad_format && lastOutsideAdData.ad_format.subject ? lastOutsideAdData.ad_format.subject : '',
        recipients,
        webhook_url: webhookUrl
      })
    });
    const data = await res.json();

    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error(data && data.detail ? data.detail : 'Direct send failed.');
    }

    contextEl.textContent = JSON.stringify({
      outside_send: data,
      ad_preview: lastOutsideAdData.ad_format || null
    }, null, 2);
    responseEl.textContent = `${lastOutsideAdData.message}\n\nDirect send: ${data.status} via ${data.provider}. ${data.detail}`;
    pushHealthEvent('Direct send complete', `${data.status.toUpperCase()} at ${nowLabel()}`);
    sessionStateEl.textContent = `State: direct send ${data.status}`;
  } catch (error) {
    responseEl.textContent = 'Direct send failed: ' + error.message;
    pushHealthEvent('Direct send failed', nowLabel());
    sessionStateEl.textContent = 'State: direct send error';
  } finally {
    if (outsideSendBtnEl) {
      outsideSendBtnEl.disabled = false;
      outsideSendBtnEl.textContent = 'Send Direct';
    }
  }
}

function parseDeliveryTarget(raw) {
  const targetRaw = String(raw || '').trim();
  const recipients = [];
  let webhookUrl = '';

  if (targetRaw) {
    if (targetRaw.startsWith('http://') || targetRaw.startsWith('https://')) {
      webhookUrl = targetRaw;
    } else {
      targetRaw.split(',').forEach((item) => {
        const clean = item.trim();
        if (clean) recipients.push(clean);
      });
    }
  }

  return { recipients, webhookUrl };
}

function activateFieldProRequest(requestId, companyName = '') {
  const id = Number(requestId);
  if (!Number.isFinite(id) || id <= 0) return;
  lastFieldProRequestData = { request_id: id };
  if (companyName && fieldProCompanyEl) {
    fieldProCompanyEl.value = String(companyName);
  }
  sessionStateEl.textContent = `State: fieldpro request #${id} selected`;
}

async function loadFieldProHistory() {
  if (!fieldProHistoryBodyEl) return;
  if (!ownerAuthorized) {
    fieldProHistoryBodyEl.innerHTML = '<tr><td colspan="6" style="color: var(--muted);">Owner session required for FieldPro history.</td></tr>';
    if (fieldProHistoryStatusEl) {
      fieldProHistoryStatusEl.textContent = 'Unlock owner mode to view FieldPro delivery history.';
    }
    return;
  }

  const filter = fieldProHistoryFilterEl && fieldProHistoryFilterEl.value
    ? String(fieldProHistoryFilterEl.value)
    : 'all';
  fieldProHistoryBodyEl.innerHTML = '<tr><td colspan="6" style="color: var(--muted);">Loading FieldPro delivery history...</td></tr>';

  try {
    const res = await fetch(`/fieldpro/delivery/history?status=${encodeURIComponent(filter)}&limit=25`, {
      headers: ownerHeaders()
    });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error((data && data.detail) || 'Unable to load FieldPro history.');
    }

    const items = Array.isArray(data.items) ? data.items : [];
    if (!items.length) {
      fieldProHistoryBodyEl.innerHTML = '<tr><td colspan="6" style="color: var(--muted);">No FieldPro delivery requests found.</td></tr>';
    } else {
      fieldProHistoryBodyEl.innerHTML = items.map((item) => {
        const updated = item.updated_at ? new Date(item.updated_at).toLocaleString() : '-';
        const actionBtn = `<button class="secondary" type="button" onclick="activateFieldProRequest(${Number(item.id)}, '${String(item.company_name || '').replace(/'/g, "&#39;")}')">Use</button>`;
        return `
          <tr>
            <td>${item.id}</td>
            <td>${item.company_name || '-'}</td>
            <td>${item.approval_status || '-'}</td>
            <td>${item.send_status || '-'}</td>
            <td>${updated}</td>
            <td>${actionBtn}</td>
          </tr>
        `;
      }).join('');
    }

    if (fieldProHistoryStatusEl) {
      const minPayment = Number(data.required_min_payment_usd || 0);
      const pinRequired = !!data.approval_pin_required;
      fieldProHistoryStatusEl.textContent = `History loaded (${items.length} rows). Min paid amount required: $${minPayment}. Approval PIN required: ${pinRequired ? 'yes' : 'no'}.`;
    }
  } catch (error) {
    fieldProHistoryBodyEl.innerHTML = `<tr><td colspan="6" style="color: var(--muted);">History load failed: ${error.message}</td></tr>`;
    if (fieldProHistoryStatusEl) {
      fieldProHistoryStatusEl.textContent = 'Unable to load FieldPro history.';
    }
  }
}

async function requestFieldProDelivery() {
  if (!ownerAuthorized) {
    responseEl.textContent = 'Owner session required for FieldPro delivery requests.';
    sessionStateEl.textContent = 'State: owner session required';
    return;
  }
  const companyName = fieldProCompanyEl && fieldProCompanyEl.value ? fieldProCompanyEl.value.trim() : '';
  const companyEmail = fieldProCompanyEmailEl && fieldProCompanyEmailEl.value ? fieldProCompanyEmailEl.value.trim() : '';
  const subscriptionIdRaw = fieldProSubscriptionIdEl && fieldProSubscriptionIdEl.value ? fieldProSubscriptionIdEl.value.trim() : '';
  const targetRaw = fieldProTargetEl && fieldProTargetEl.value ? fieldProTargetEl.value : '';
  const parsedTarget = parseDeliveryTarget(targetRaw);

  if (!companyName) {
    responseEl.textContent = 'Enter the company name first.';
    sessionStateEl.textContent = 'State: fieldpro request blocked';
    return;
  }

  if (!companyEmail && !parsedTarget.webhookUrl && !parsedTarget.recipients.length) {
    responseEl.textContent = 'Provide a company email, recipients, or webhook target.';
    sessionStateEl.textContent = 'State: fieldpro request blocked';
    return;
  }

  if (fieldProRequestBtnEl) {
    fieldProRequestBtnEl.disabled = true;
    fieldProRequestBtnEl.textContent = 'Requesting...';
  }

  try {
    const payload = {
      user_id: 'web',
      company_name: companyName,
      company_email: companyEmail,
      recipients: parsedTarget.recipients,
      webhook_url: parsedTarget.webhookUrl,
      payment_subscription_id: subscriptionIdRaw ? Number(subscriptionIdRaw) : null,
    };

    const res = await fetch('/fieldpro/delivery/request', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify(payload)
    });
    const data = await res.json();

    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error(data && data.detail ? data.detail : 'FieldPro delivery request failed.');
    }

    lastFieldProRequestData = data;
    contextEl.textContent = JSON.stringify({ fieldpro_delivery_request: data }, null, 2);
    responseEl.textContent = `FieldPro request #${data.request_id} created. Status: ${data.status}. ${data.next_action}`;
    pushHealthEvent('FieldPro request created', nowLabel());
    sessionStateEl.textContent = `State: fieldpro request ${data.status}`;
    await loadFieldProHistory();
  } catch (error) {
    responseEl.textContent = 'FieldPro request failed: ' + error.message;
    pushHealthEvent('FieldPro request failed', nowLabel());
    sessionStateEl.textContent = 'State: fieldpro request error';
  } finally {
    if (fieldProRequestBtnEl) {
      fieldProRequestBtnEl.disabled = false;
      fieldProRequestBtnEl.textContent = 'Request FieldPro Send';
    }
  }
}

async function approveFieldProDelivery() {
  if (!ownerAuthorized) {
    responseEl.textContent = 'Owner session required for FieldPro approval.';
    sessionStateEl.textContent = 'State: owner session required';
    return;
  }
  if (!lastFieldProRequestData || !lastFieldProRequestData.request_id) {
    responseEl.textContent = 'Create a FieldPro request first.';
    sessionStateEl.textContent = 'State: fieldpro approval blocked';
    return;
  }

  const approver = fieldProApproverEl && fieldProApproverEl.value ? fieldProApproverEl.value.trim() : 'owner';
  const approvalPin = fieldProApprovalPinEl && fieldProApprovalPinEl.value ? fieldProApprovalPinEl.value.trim() : '';
  const requestId = Number(lastFieldProRequestData.request_id);

  if (fieldProApproveBtnEl) {
    fieldProApproveBtnEl.disabled = true;
    fieldProApproveBtnEl.textContent = 'Approving...';
  }

  try {
    const res = await fetch(`/fieldpro/delivery/${requestId}/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({ approver_name: approver, approve: true, approval_pin: approvalPin })
    });
    const data = await res.json();

    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error(data && data.detail ? data.detail : 'Approval failed.');
    }

    lastFieldProRequestData = { ...lastFieldProRequestData, ...data };
    contextEl.textContent = JSON.stringify({ fieldpro_delivery_approval: data }, null, 2);
    responseEl.textContent = `FieldPro request #${requestId} approved by ${approver}.`;
    pushHealthEvent('FieldPro approved', nowLabel());
    sessionStateEl.textContent = 'State: fieldpro approved';
    await loadFieldProHistory();
  } catch (error) {
    responseEl.textContent = 'FieldPro approval failed: ' + error.message;
    pushHealthEvent('FieldPro approval failed', nowLabel());
    sessionStateEl.textContent = 'State: fieldpro approval error';
  } finally {
    if (fieldProApproveBtnEl) {
      fieldProApproveBtnEl.disabled = false;
      fieldProApproveBtnEl.textContent = 'Approve';
    }
  }
}

async function sendFieldProDelivery() {
  if (!ownerAuthorized) {
    responseEl.textContent = 'Owner session required for FieldPro software delivery.';
    sessionStateEl.textContent = 'State: owner session required';
    return;
  }
  if (!lastFieldProRequestData || !lastFieldProRequestData.request_id) {
    responseEl.textContent = 'Create a FieldPro request first.';
    sessionStateEl.textContent = 'State: fieldpro send blocked';
    return;
  }

  const requestId = Number(lastFieldProRequestData.request_id);
  if (fieldProSendBtnEl) {
    fieldProSendBtnEl.disabled = true;
    fieldProSendBtnEl.textContent = 'Sending...';
  }

  try {
    const res = await fetch(`/fieldpro/delivery/${requestId}/send`, {
      method: 'POST',
      headers: ownerHeaders()
    });
    const data = await res.json();

    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      throw new Error(data && data.detail ? data.detail : 'FieldPro send failed.');
    }

    lastFieldProRequestData = { ...lastFieldProRequestData, ...data };
    contextEl.textContent = JSON.stringify({ fieldpro_delivery_send: data }, null, 2);
    responseEl.textContent = `FieldPro software delivery ${data.status} via ${data.provider}. ${data.detail} Link: ${data.software_url || 'N/A'}`;
    pushHealthEvent('FieldPro delivery sent', nowLabel());
    sessionStateEl.textContent = `State: fieldpro send ${data.status}`;
    await loadFieldProHistory();
  } catch (error) {
    responseEl.textContent = 'FieldPro send failed: ' + error.message;
    pushHealthEvent('FieldPro send failed', nowLabel());
    sessionStateEl.textContent = 'State: fieldpro send error';
  } finally {
    if (fieldProSendBtnEl) {
      fieldProSendBtnEl.disabled = false;
      fieldProSendBtnEl.textContent = 'Send FieldPro Software';
    }
  }
}

async function runControlAction() {
  if (!ownerAuthorized) {
    setAmaraControlStatus('Owner unlock required before running control actions.', false);
    return;
  }
  const action = controlActionEl ? controlActionEl.value : 'run_all';
  const permissionGranted = controlActionPermissionEl ? controlActionPermissionEl.checked : false;
  if (!permissionGranted) {
    setAmaraControlStatus('Check Allow run before Amara runs approved actions.', false);
    return;
  }
  try {
    const res = await fetch('/amara/control/run-action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({
        action,
        permission_granted: permissionGranted,
        requested_by: 'owner'
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Unable to run control action.');
    if (controlActionOutputEl) {
      controlActionOutputEl.style.display = '';
      controlActionOutputEl.textContent = JSON.stringify(data, null, 2);
    }
    setAmaraControlStatus(`Ran approved action: ${data.action}.`);
    pushHealthEvent('Control action run', data.action || nowLabel());
  } catch (error) {
    setAmaraControlStatus(error.message || 'Unable to run control action.', false);
  }
}

function setCoderStatus(message, good = true) {
  if (!coderStatusEl) return;
  coderStatusEl.className = good ? 'subscription-status good' : 'subscription-status bad';
  coderStatusEl.textContent = message;
}

function parseCoderTargetFiles() {
  if (!coderTargetFilesEl) return [];
  return coderTargetFilesEl.value
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);
}

async function runCoderAssist() {
  if (!ownerAuthorized) {
    setCoderStatus('Owner unlock required before using Elite Coder Mode.', false);
    return;
  }
  const task = coderTaskEl ? coderTaskEl.value.trim() : '';
  if (!task) {
    setCoderStatus('Describe the coding task first.', false);
    return;
  }
  const permissionGranted = coderPermissionEl ? coderPermissionEl.checked : false;
  if (!permissionGranted) {
    setCoderStatus('Check Allow coder assist before asking Elite Coder Mode.', false);
    return;
  }
  try {
    setCoderStatus('Elite Coder Mode is thinking through the safest implementation path...');
    const res = await fetch('/amara/coder/assist', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({
        task,
        mode: coderModeEl ? coderModeEl.value : 'implement',
        target_files: parseCoderTargetFiles(),
        permission_granted: permissionGranted,
        requested_by: 'owner'
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data && data.detail ? data.detail : 'Elite Coder Mode failed.');
    lastCoderSuggestion = data.coder;
    if (coderOutputEl) {
      coderOutputEl.style.display = '';
      coderOutputEl.textContent = JSON.stringify(data.coder, null, 2);
    }
    if (coderDoTaskMainBtnEl) coderDoTaskMainBtnEl.disabled = false;
    setCoderStatus(`Elite Coder Mode ready: ${data.coder.intent}.`);
    pushHealthEvent('Elite Coder Mode generated plan', data.coder.intent || nowLabel());
  } catch (error) {
    if (coderDoTaskMainBtnEl) coderDoTaskMainBtnEl.disabled = true;
    setCoderStatus(error.message || 'Elite Coder Mode failed.', false);
  }
}

async function doApprovedCoderTask() {
  if (!ownerAuthorized) {
    setCoderStatus('Owner unlock required before doing approved coder tasks.', false);
    return;
  }
  const task = coderTaskEl ? coderTaskEl.value.trim() : '';
  if (!task) {
    setCoderStatus('Describe the coding task first.', false);
    return;
  }
  if (!lastCoderSuggestion) {
    setCoderStatus('Ask Elite Coder for a suggestion first, then approve doing it.', false);
    return;
  }
  const permissionGranted = coderPermissionEl ? coderPermissionEl.checked : false;
  if (!permissionGranted) {
    setCoderStatus('Keep Allow coder assist checked before doing the approved task.', false);
    return;
  }
  try {
    if (coderDoTaskMainBtnEl) coderDoTaskMainBtnEl.disabled = true;
    setCoderStatus('Amara is doing the approved task...');
    const res = await fetch('/amara/coder/do-task', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({
        task,
        mode: coderModeEl ? coderModeEl.value : 'implement',
        target_files: parseCoderTargetFiles(),
        permission_granted: permissionGranted,
        suggestion: lastCoderSuggestion,
        requested_by: 'owner'
      })
    });
    const data = await res.json();
    if (!res.ok && !data.execution) throw new Error(data && data.detail ? data.detail : 'Approved coder task failed.');
    if (coderOutputEl) {
      coderOutputEl.style.display = '';
      coderOutputEl.textContent = JSON.stringify(data.execution || data, null, 2);
    }
    const done = data.execution && data.execution.done;
    setCoderStatus(done ? 'Approved coder task completed.' : 'Approved coder task ran and needs attention.', done);
    pushHealthEvent('Elite Coder Mode did approved task', done ? 'completed' : 'needs attention');
  } catch (error) {
    setCoderStatus(error.message || 'Approved coder task failed.', false);
  } finally {
    if (coderDoTaskMainBtnEl) coderDoTaskMainBtnEl.disabled = false;
  }
}

function renderProviderStatus(status) {
  if (!providerPillEl || !status) return;
  latestProviderStatus = status;
  updateDashboardMetrics();

  providerPillEl.classList.remove('warn', 'bad');
  const providerName = String(status.provider || 'unknown').toUpperCase();
  if (providerModeSelectEl && status.provider) {
    providerModeSelectEl.value = status.provider;
  }

  if (status.provider === 'ollama') {
    if (status.ollama_reachable) {
      providerPillEl.textContent = `Provider: ${providerName} online`;
      if (providerNoteEl) {
        providerNoteEl.textContent = 'Ollama mode is active. Auto failover is disabled in this mode.';
      }
    } else {
      providerPillEl.textContent = `Provider: ${providerName} offline`;
      providerPillEl.classList.add('bad');
      if (providerNoteEl) {
        providerNoteEl.textContent = 'Ollama mode is active but Ollama is unreachable.';
      }
    }
    return;
  }

  if (status.provider === 'openai') {
    if (status.openai_configured) {
      providerPillEl.textContent = `Provider: ${providerName} ready`;
      if (providerNoteEl) providerNoteEl.textContent = 'OpenAI mode is active with API key configured.';
    } else {
      providerPillEl.textContent = `Provider: ${providerName} key missing`;
      providerPillEl.classList.add('bad');
      if (providerNoteEl) providerNoteEl.textContent = 'OpenAI mode is active but OPENAI_API_KEY is missing.';
    }
    return;
  }

  if (status.provider === 'auto') {
    if (status.ollama_reachable) {
      providerPillEl.textContent = `Provider: ${providerName} (Ollama primary)`;
      if (providerNoteEl) {
        providerNoteEl.textContent = status.openai_configured
          ? 'Auto mode is active: Ollama primary, OpenAI fallback ready.'
          : 'Auto mode is active: Ollama primary, OpenAI fallback not configured.';
      }
    } else {
      providerPillEl.textContent = `Provider: ${providerName} (fallback path)`;
      providerPillEl.classList.add(status.openai_configured ? 'warn' : 'bad');
      if (providerNoteEl) {
        providerNoteEl.textContent = status.openai_configured
          ? 'Ollama is unreachable; Auto mode will use OpenAI fallback.'
          : 'Ollama is unreachable and OpenAI fallback is not configured.';
      }
    }
    return;
  }

  providerPillEl.textContent = `Provider: ${providerName}`;
  providerPillEl.classList.add('warn');
  if (providerNoteEl) providerNoteEl.textContent = 'Provider mode is set to a custom value. Verify backend routing.';
}

async function loadProviderStatus() {
  try {
    const res = await fetch('/provider/status');
    const data = await res.json();
    renderProviderStatus(data);
    updateDashboardMetrics();
  } catch (error) {
    if (providerPillEl) {
      providerPillEl.classList.remove('warn');
      providerPillEl.classList.add('bad');
      providerPillEl.textContent = 'Provider: unavailable';
    }
    if (providerNoteEl) providerNoteEl.textContent = 'Unable to load provider status from backend.';
    pushHealthEvent('Provider status unavailable', nowLabel());
  }
}

async function applyProviderMode() {
  if (!providerModeSelectEl || !applyProviderModeBtnEl) return;

  const mode = providerModeSelectEl.value;
  applyProviderModeBtnEl.disabled = true;
  applyProviderModeBtnEl.textContent = 'Changing...';

  try {
    const res = await fetch('/provider/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...ownerHeaders() },
      body: JSON.stringify({ mode })
    });
    const data = await res.json();

    if (!res.ok) {
      if (res.status === 403) {
        handleOwnerAuthFailure((data && data.detail) || 'Owner session required.');
      }
      const detail = data && data.detail ? data.detail : 'Unable to change provider mode.';
      if (providerNoteEl) providerNoteEl.textContent = detail;
      if (providerPillEl) {
        providerPillEl.classList.remove('warn');
        providerPillEl.classList.add('bad');
      }
      sessionStateEl.textContent = 'State: mode change failed';
      return;
    }

    renderProviderStatus(data);
    pushHealthEvent('Provider mode changed', `${String(mode).toUpperCase()} at ${nowLabel()}`);
    sessionStateEl.textContent = `State: mode changed to ${mode}`;
  } catch (error) {
    if (providerNoteEl) providerNoteEl.textContent = 'Provider mode request failed: ' + error.message;
    if (providerPillEl) {
      providerPillEl.classList.remove('warn');
      providerPillEl.classList.add('bad');
    }
    sessionStateEl.textContent = 'State: mode change error';
  } finally {
    applyProviderModeBtnEl.disabled = false;
    applyProviderModeBtnEl.textContent = 'Change mode';
  }
}

const AVATAR_EMOTIONS = new Set([
  'neutral', 'joy', 'calm', 'sadness', 'anger', 'curious', 'confused', 'confident'
]);

function normalizeAvatarEmotion(value) {
  const normalized = String(value || 'neutral').trim().toLowerCase();
  if (normalized === 'happy' || normalized === 'excited') return 'joy';
  if (normalized === 'sad') return 'sadness';
  if (normalized === 'focused') return 'confident';
  if (normalized === 'frustrated') return 'anger';
  return AVATAR_EMOTIONS.has(normalized) ? normalized : 'neutral';
}

function resolveAvatarEmotion(payload) {
  if (typeof payload === 'string') {
    return { emotion: normalizeAvatarEmotion(payload), intensity: 0.62 };
  }

  const source = payload || {};
  const user = source.user_emotion || {};
  const bot = source.bot_emotion || source.emotional_state || source;
  const userEmotion = normalizeAvatarEmotion(user.primary_emotion);
  const botEmotion = normalizeAvatarEmotion(bot.current_emotion);
  const expressiveUserEmotions = new Set(['joy', 'sadness', 'anger', 'curious', 'confused']);
  const emotion = expressiveUserEmotions.has(userEmotion) ? userEmotion : botEmotion;
  const rawIntensity = user.confidence ?? bot.mood ?? source.mood ?? 0.5;
  const intensity = Math.max(0.18, Math.min(1, Number(rawIntensity) || 0.5));
  return { emotion, intensity };
}

function refreshAvatarLabels(isSpeaking = avatarWrapEl && avatarWrapEl.classList.contains('speaking')) {
  const label = avatarEmotion.charAt(0).toUpperCase() + avatarEmotion.slice(1);
  if (avatarEmotionLabelEl) avatarEmotionLabelEl.textContent = label;
  if (avatarBadgeEl) {
    avatarBadgeEl.textContent = isSpeaking ? 'Speaking' : (avatarThinking ? 'Thinking' : `Amara · ${label}`);
  }
  if (avatarStatusEl) {
    avatarStatusEl.textContent = isSpeaking
      ? `Amara is speaking · ${label}`
      : (avatarThinking ? 'Amara is reading the moment...' : `Emotion-aware presence · ${label}`);
  }
  if (avatarWrapEl) {
    avatarWrapEl.setAttribute('aria-label', `Amara avatar, ${label.toLowerCase()} emotion${isSpeaking ? ', speaking' : ''}`);
  }
}

function setAvatarEmotion(payload) {
  const resolved = resolveAvatarEmotion(payload);
  avatarEmotion = resolved.emotion;
  avatarEmotionIntensity = resolved.intensity;
  if (avatarPresenceEl) {
    avatarPresenceEl.dataset.emotion = avatarEmotion;
    avatarPresenceEl.style.setProperty('--emotion-level', avatarEmotionIntensity.toFixed(2));
  }
  refreshAvatarLabels();
}

function setAvatarThinking(isThinking) {
  avatarThinking = Boolean(isThinking);
  if (avatarWrapEl) avatarWrapEl.classList.toggle('thinking', avatarThinking);
  refreshAvatarLabels();
}

function setAvatarSpeaking(isSpeaking) {
  if (!avatarWrapEl) return;
  avatarWrapEl.classList.toggle('speaking', isSpeaking);
  refreshAvatarLabels(isSpeaking);
}

function findPreferredFemaleVoiceIndex(voices, preferredHint = '') {
  if (!voices || !voices.length) return -1;

  const rankedHints = [
    'zira', 'samantha', 'victoria', 'female', 'woman', 'jenny', 'joanna',
    'aria', 'ava', 'emma', 'olivia', 'hazel', 'salli', 'moira', 'susan'
  ];

  const hint = String(preferredHint || '').trim().toLowerCase();
  if (hint) {
    rankedHints.unshift(hint);
  }

  const pool = voices.map((voice, idx) => ({
    voice,
    idx,
    text: `${(voice.name || '').toLowerCase()} ${(voice.lang || '').toLowerCase()}`,
  }));

  for (const hint of rankedHints) {
    const found = pool.find((item) => item.text.includes(hint));
    if (found) return found.idx;
  }

  return pool.length ? pool[0].idx : -1;
}

function updateVoiceList() {
  if (!voiceSelectEl || !window.speechSynthesis) return;
  const voices = window.speechSynthesis.getVoices();
  if (voiceMetaEl) {
    if (!voices.length) {
      voiceMetaEl.textContent = 'Voices loaded: none detected yet';
    } else {
      const languageCodes = new Set(
        voices
          .map((voice) => String(voice.lang || '').trim())
          .filter((lang) => Boolean(lang))
      );
      const languageCount = languageCodes.size;
      voiceMetaEl.textContent = `Voices loaded: ${voices.length} across ${languageCount} language${languageCount === 1 ? '' : 's'}`;
    }
  }

  const previousName = voiceSelectEl.dataset.preferredVoiceName || '';
  const options = voices
    .map((voice, idx) => `<option value="${idx}">${voice.name} (${voice.lang})</option>`)
    .join('');
  voiceSelectEl.innerHTML = options || '<option value="">System default voice</option>';

  if (!voices.length) return;

  let selectedIndex = voices.findIndex((voice) => voice.name === previousName);
  if (selectedIndex < 0) {
    selectedIndex = findPreferredFemaleVoiceIndex(voices, voiceHintFromConfig);
  }
  if (selectedIndex < 0) {
    selectedIndex = 0;
  }

  voiceSelectEl.value = String(selectedIndex);
  voiceSelectEl.dataset.preferredVoiceName = voices[selectedIndex] ? voices[selectedIndex].name : '';

  if (!voiceSelectEl.dataset.boundChangeHandler) {
    voiceSelectEl.addEventListener('change', () => {
      const allVoices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
      const selected = Number(voiceSelectEl.value);
      if (selected >= 0 && allVoices[selected]) {
        voiceSelectEl.dataset.preferredVoiceName = allVoices[selected].name;
      }
    });
    voiceSelectEl.dataset.boundChangeHandler = '1';
  }
}

function speakAsAIHuman(text) {
  if (!voiceEnabledEl || !voiceEnabledEl.checked || !window.speechSynthesis) {
    return Promise.resolve();
  }

  return new Promise((resolve) => {
    const content = (text || '').trim();
    if (!content) {
      resolve();
      return;
    }

    if (speakingUtt) {
      window.speechSynthesis.cancel();
      speakingUtt = null;
    }

    const utt = new SpeechSynthesisUtterance(content.slice(0, 900));
    utt.rate = 0.94;
    utt.pitch = 1.03;
    utt.onstart = () => setAvatarSpeaking(true);
    utt.onend = () => {
      speakingUtt = null;
      setAvatarSpeaking(false);
      resolve();
    };
    utt.onerror = () => {
      speakingUtt = null;
      setAvatarSpeaking(false);
      resolve();
    };

    const voices = window.speechSynthesis.getVoices();
    const selected = voiceSelectEl && voiceSelectEl.value !== '' ? Number(voiceSelectEl.value) : -1;
    if (selected >= 0 && voices[selected]) {
      utt.voice = voices[selected];
    } else {
      const fallbackIndex = findPreferredFemaleVoiceIndex(voices, voiceHintFromConfig);
      if (fallbackIndex >= 0 && voices[fallbackIndex]) {
        utt.voice = voices[fallbackIndex];
      }
    }

    speakingUtt = utt;
    window.speechSynthesis.speak(utt);
  });
}

async function startAIHumanRealtime() {
  if (enableHumanFeedBtnEl) {
    enableHumanFeedBtnEl.disabled = true;
    enableHumanFeedBtnEl.textContent = 'Starting Modes 1 + 2...';
  }

  try {
    const res = await fetch('/ai-human/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: messageInput.value || '' })
    });
    aiHumanConfig = await res.json();

    if (aiHumanConfig.enabled && aiHumanConfig.mode === 'stream' && aiHumanConfig.stream_url) {
      if (humanVideoEl) {
        humanVideoEl.srcObject = null;
        humanVideoEl.src = aiHumanConfig.stream_url;
        humanVideoEl.muted = true;
        humanVideoEl.loop = true;
        await humanVideoEl.play().catch(() => {});
      }
      humanFeedStream = { type: 'ai_stream' };
      if (avatarWrapEl) avatarWrapEl.classList.add('streaming');
      if (humanPlaceholderEl) humanPlaceholderEl.style.display = 'none';
      if (avatarStatusEl) avatarStatusEl.textContent = 'Modes 1 + 2 Active';
      if (avatarBadgeEl) avatarBadgeEl.textContent = 'AI Live';
      if (enableHumanFeedBtnEl) {
        enableHumanFeedBtnEl.textContent = 'Modes 1 + 2 On';
      }
      return;
    }

    if (avatarWrapEl) avatarWrapEl.classList.remove('streaming');
    if (avatarStatusEl) avatarStatusEl.textContent = 'Emotion animation + voice active';
    if (avatarBadgeEl) avatarBadgeEl.textContent = `Amara · ${avatarEmotion.charAt(0).toUpperCase() + avatarEmotion.slice(1)}`;
    if (humanPlaceholderEl) {
      humanPlaceholderEl.style.display = 'none';
      humanPlaceholderEl.textContent = '';
    }
    if (enableHumanFeedBtnEl) {
      enableHumanFeedBtnEl.textContent = 'Amara Active';
    }
  } catch (error) {
    if (avatarStatusEl) avatarStatusEl.textContent = 'Mode 1 unavailable. Mode 2 remains ready.';
    if (enableHumanFeedBtnEl) {
      enableHumanFeedBtnEl.textContent = 'Start Modes 1 + 2';
    }
  } finally {
    if (enableHumanFeedBtnEl) enableHumanFeedBtnEl.disabled = false;
  }
}

async function loadClientConfig() {
  try {
    const res = await fetch('/client/config');
    const data = await res.json();
    voiceHintFromConfig = data && data.default_voice_hint ? String(data.default_voice_hint) : '';
    ownerLoginEnabled = !!(data && data.owner_login_enabled);
    promoVideoUrlFromConfig = data && data.promo_video_url ? String(data.promo_video_url) : '';
    if (window.speechSynthesis) {
      updateVoiceList();
    }
    loadFieldProPromoVideo(0);
  } catch (error) {
    voiceHintFromConfig = '';
    ownerLoginEnabled = true;
    promoVideoUrlFromConfig = '';
  }
}

function setPrompt(text) {
  messageInput.value = text;
  messageInput.focus();
  renderIntelligence(text, '', null);
  updateDashboardMetrics();
}

function classifyIntent(text) {
  const value = (text || '').toLowerCase();
  if (/panelboard|breaker|voltage|power|fuse|phase|outage|energized|equipment|measurement|readings|fault|gear/.test(value)) return 'Field troubleshooting';
  if (/lunch|meal|eat|cook|kitchen|recipe|food|prep/.test(value)) return 'Meal prep';
  if (/draft|message|customer update|summary/.test(value)) return 'Communication draft';
  if (/checklist|step[- ]by[- ]step|verify|procedure/.test(value)) return 'Operational checklist';
  if (/design|ui|layout|interface|visual/.test(value)) return 'Interface design';
  return 'General assistant';
}

function inferUrgency(text) {
  const value = (text || '').toLowerCase();
  if (/lunch|hungry|eat now|meal now/.test(value)) return 'Medium';
  if (/no power|dead|urgent|asap|down|failing|unsafe|energized|fault/.test(value)) return 'High';
  if (/issue|trouble|problem|support|help/.test(value)) return 'Medium';
  return 'Low';
}

function inferStructure(text) {
  const value = (text || '').toLowerCase();
  if (/checklist|step|1[.]|2[.]|3[.]|bullets?/.test(value)) return 'Procedural';
  if (/lunch|meal|recipe|prep/.test(value)) return 'Task-based';
  if (/summary|draft|update|response/.test(value)) return 'Narrative';
  if (/compare|difference|options|tradeoff/.test(value)) return 'Comparative';
  return 'Open-ended';
}

function extractTags(responseText, analysis) {
  const tags = [];
  if (responseText && responseText.length > 120) tags.push('Detailed response');
  if ((analysis && analysis.confidence >= 0.5) || /confidence: 50%/i.test(responseText)) tags.push('Confidence shown');
  if (/step|check|verify|measure|inspect/i.test(responseText)) tags.push('Actionable steps');
  if (/empathy|listening|here with you|understand/i.test(responseText)) tags.push('Empathy layer');
  return tags.slice(0, 4);
}

function buildNextCourse(prompt, response, intent, urgency, structure) {
  const hasResponse = !!(response && response.trim());
  const urgent = urgency === 'High';
  if (intent === 'Field troubleshooting') {
    return [
      urgent ? 'Make the area safe, identify affected equipment, and stop before opening energized gear.' : 'Confirm the asset, symptom, and current operating state.',
      'Gather measurements, photos, QR or serial details, and recent work history before changing parts.',
      hasResponse ? 'Convert the response into a verification checklist and record results after each step.' : 'Ask Amara for a safety-first diagnostic sequence with expected readings.',
      'Escalate if readings are unsafe, the fault repeats, or the scope crosses your authorization.'
    ];
  }
  if (intent === 'Communication draft') {
    return [
      'Confirm audience, impact, current status, owner, and next update time.',
      'Send a short update with confirmed facts only and separate assumptions from decisions.',
      'Prepare a follow-up version for technical readers and a shorter version for customers.',
      'Track open questions so Amara can revise the message as facts change.'
    ];
  }
  if (intent === 'Operational checklist') {
    return [
      'Define done criteria and the first verifiable checkpoint.',
      'Group tasks by owner, dependency, and field sequence.',
      'Run the checklist once in dry-run mode before execution.',
      'Capture blockers and ask Amara to revise the order if conditions change.'
    ];
  }
  if (intent === 'Meal prep') {
    return [
      'List available ingredients and time limit.',
      'Choose the fastest safe prep path and start any heat or water first.',
      'Batch cleanup into idle cooking time.',
      'Save the successful meal pattern for next time.'
    ];
  }
  return [
    'Clarify the outcome you want and any hard constraints.',
    structure === 'Stepwise' ? 'Follow the steps in order and pause at the first uncertain result.' : 'Ask one focused follow-up to remove the biggest uncertainty.',
    hasResponse ? 'Turn the response into a short action list with owner, timing, and evidence.' : 'Ask Amara for a concise plan with assumptions called out.',
    'Review what changed after the next action and let Amara update the plan.'
  ];
}

function renderNextCourse(prompt, response, intent, urgency, structure) {
  latestNextCourse = buildNextCourse(prompt, response, intent, urgency, structure);
  if (nextCourseSummaryEl) {
    nextCourseSummaryEl.textContent = `Thinking ahead for ${intent.toLowerCase()} with ${urgency.toLowerCase()} urgency.`;
  }
  if (nextCourseListEl) {
    const labels = ['Immediate', 'Next', 'Then', 'Watch for'];
    nextCourseListEl.innerHTML = latestNextCourse.map((item, index) => `
      <div class="history-item">
        <div class="history-meta"><span>${labels[index] || 'Action'}</span><span>${nowLabel()}</span></div>
        <p class="history-bot">${scannerHtml(item)}</p>
      </div>
    `).join('');
  }
}

function sendNextCourseToPrompt() {
  if (!latestNextCourse.length) return;
  const planText = latestNextCourse.map((item, index) => `${index + 1}. ${item}`).join('\\n');
  setPrompt(`Use this next course of action and help me execute it:\\n${planText}`);
  pushHealthEvent('Next course moved to prompt', nowLabel());
}

function renderIntelligence(prompt, response, analysis) {
  const intent = classifyIntent(prompt);
  const urgency = inferUrgency(prompt);
  const structure = inferStructure(prompt);
  const nextAction = intent === 'Field troubleshooting'
    ? 'Lead with diagnostics and safety checks'
    : intent === 'Meal prep'
      ? 'Turn available ingredients into a fast meal plan'
    : intent === 'Communication draft'
      ? 'Shape the message for a specific audience'
      : intent === 'Operational checklist'
        ? 'Break the task into verifiable steps'
        : 'Ask one clarifying question';

  designSummaryEl.textContent = `Adaptive layout tuned for ${intent.toLowerCase()} with ${urgency.toLowerCase()} urgency and ${structure.toLowerCase()} structure.`;
  intelIntentEl.textContent = intent;
  intelUrgencyEl.textContent = urgency;
  intelStructureEl.textContent = structure;
  intelNextEl.textContent = nextAction;
  renderNextCourse(prompt, response || '', intent, urgency, structure);

  const tags = extractTags(response || '', analysis || {});
  intelTagsEl.innerHTML = tags.length
    ? tags.map((tag) => `<span class="intel-tag">${tag}</span>`).join('')
    : '<span class="intel-tag">Awaiting response</span>';
}

function renderHistory(entries) {
  if (!entries || !entries.length) {
    historyEl.innerHTML = '<div class="small">No recent turns found.</div>';
    return;
  }

  historyEl.innerHTML = entries.map((entry) => {
    const userMessage = entry.user_message || 'No message';
    const botResponse = entry.bot_response || 'No response';
    const createdAt = entry.created_at ? new Date(entry.created_at).toLocaleString() : 'Unknown time';
    return `
      <div class="history-item">
        <div class="history-meta">
          <span>${createdAt}</span>
          <span>${userMessage.slice(0, 44)}</span>
        </div>
        <p class="history-user">User: ${userMessage}</p>
        <p class="history-bot">Amara: ${botResponse}</p>
      </div>
    `;
  }).join('');
}

async function loadHistory() {
  try {
    const res = await fetch('/history/web');
    const data = await res.json();
    renderHistory(data.slice(0, 5));
    if (latestState) latestState.recent_history_count = data.length;
    updateDashboardMetrics();
  } catch (error) {
    historyEl.innerHTML = '<div class="small">Unable to load history: ' + error.message + '</div>';
  }
}

async function send() {
  const message = messageInput.value.trim();
  const speaker = dialogueSpeakerEl && dialogueSpeakerEl.value ? dialogueSpeakerEl.value : 'me';
  const audience = dialogueAudienceEl && dialogueAudienceEl.value ? dialogueAudienceEl.value : 'me';
  if (!message) {
    responseEl.textContent = 'Enter a prompt first.';
    return;
  }

  sendBtn.disabled = true;
  sendBtn.textContent = 'Sending...';
  setAvatarThinking(true);
  let spoke = false;

  try {
    pushHealthEvent('Message sent', nowLabel());
    const res = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, user_id: 'web', speaker, audience })
    });
    const data = await res.json();
    if (!res.ok) throw new Error((data && data.detail) || 'Amara could not complete the request.');
    responseEl.textContent = data.message;
    contextEl.textContent = JSON.stringify({
      dialogue_context: data.dialogue_context,
      emotional_context: data.emotional_context,
      intellectual_analysis: data.intellectual_analysis
    }, null, 2);
    renderIntelligence(message, data.message, data.intellectual_analysis || {});
    setAvatarThinking(false);
    setAvatarEmotion(data.emotional_context || 'neutral');
    latestState = {
      ...(latestState || {}),
      last_intellectual_analysis: data.intellectual_analysis || null,
      last_response: data.message || ''
    };
    updateDashboardMetrics();
    await speakAsAIHuman(data.message);
    spoke = true;
    await loadHistory();
    pushHealthEvent('Dialogue response received', `${speaker} -> ${audience}`);
    sessionStateEl.textContent = `State: response received (${speaker} -> ${audience})`;
  } catch (error) {
    setAvatarThinking(false);
    setAvatarEmotion('confused');
    responseEl.textContent = 'Request failed: ' + error.message;
    renderIntelligence(message, error.message, null);
    pushHealthEvent('Request failed', nowLabel());
    sessionStateEl.textContent = 'State: request error';
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = 'Send to Amara';
    if (!spoke) setAvatarSpeaking(false);
    setAvatarThinking(false);
  }
}

async function getState() {
  const res = await fetch('/state');
  const data = await res.json();
  latestState = data;
  setAvatarEmotion(data.emotional_state || 'neutral');
  contextEl.textContent = JSON.stringify(data, null, 2);
  designSummaryEl.textContent = 'Adaptive layout refreshed from current assistant state.';
  sessionStateEl.textContent = 'State: refreshed';
  updateDashboardMetrics();
  pushHealthEvent('State refreshed', nowLabel());
  await loadProviderStatus();
  await loadHistory();
}

async function resetChat() {
  const res = await fetch('/reset', { method: 'POST' });
  responseEl.textContent = (await res.json()).message;
  latestState = null;
  setAvatarThinking(false);
  setAvatarEmotion('neutral');
  renderIntelligence('', '', null);
  updateDashboardMetrics();
  pushHealthEvent('Chat reset', nowLabel());
  await loadHistory();
  sessionStateEl.textContent = 'State: reset';
}

if (commandPaletteEl) {
  commandPaletteEl.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      applyCommandPalette();
    }
  });
}

if (subscriptionPlanEl) {
  subscriptionPlanEl.addEventListener('change', (event) => {
    selectPlan((event.target && event.target.value) || selectedPlanId);
  });
}

if (billingCycleEl) {
  billingCycleEl.addEventListener('change', () => {
    renderPricingPlans();
  });
}

if (subscribeBtnEl) {
  subscribeBtnEl.onclick = () => createCheckoutFromForm();
}

messageInput.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    send();
  }
});

setPrompt('Help me troubleshoot panelboard PNL-001 that has no power.');
setAvatarEmotion('neutral');
if (window.speechSynthesis) {
  updateVoiceList();
  window.speechSynthesis.onvoiceschanged = updateVoiceList;
}
loadProviderStatus();
getState();
renderIntelligence(messageInput.value, '', null);
loadHistory();
renderHealthTimeline();
updateDashboardMetrics();
renderAllSparks();
ensureSparkDecayLoop();
loadScannerRecords();
applyUserPage();
window.addEventListener('hashchange', () => applyUserPage());

function updateInstallStatus(message) {
  if (installAmaraStatusEl) installAmaraStatusEl.textContent = message;
}

function setupAmaraInstall() {
  if (!installAmaraBtnEl) return;
  installAmaraBtnEl.disabled = true;
  updateInstallStatus('Amara can be installed from supported browsers after the app is ready.');

  window.addEventListener('beforeinstallprompt', (event) => {
    event.preventDefault();
    deferredInstallPrompt = event;
    installAmaraBtnEl.disabled = false;
    updateInstallStatus('Install Amara on this device for quick access.');
  });

  window.addEventListener('appinstalled', () => {
    deferredInstallPrompt = null;
    installAmaraBtnEl.disabled = true;
    updateInstallStatus('Amara is installed on this device.');
    pushHealthEvent('Amara installed', nowLabel());
  });

  if (window.matchMedia && window.matchMedia('(display-mode: standalone)').matches) {
    installAmaraBtnEl.disabled = true;
    updateInstallStatus('Amara is running as an installed app.');
  }
}

async function installAmaraApp() {
  if (!deferredInstallPrompt) {
    updateInstallStatus('Use your browser menu to install Amara if the install prompt is not available yet.');
    return;
  }
  deferredInstallPrompt.prompt();
  const result = await deferredInstallPrompt.userChoice;
  deferredInstallPrompt = null;
  if (result && result.outcome === 'accepted') {
    updateInstallStatus('Installing Amara on this device...');
  } else {
    updateInstallStatus('Install canceled. You can install Amara later from this button or browser menu.');
  }
}

async function registerAmaraServiceWorker() {
  if (!('serviceWorker' in navigator)) {
    updateInstallStatus('This browser does not support installable web apps.');
    return;
  }
  try {
    await navigator.serviceWorker.register('/service-worker.js');
    updateInstallStatus('Amara install support is ready for this device.');
  } catch (error) {
    updateInstallStatus('Install support is unavailable: ' + error.message);
  }
}

async function initializeViewerAccess() {
  ownerSessionExpiresAt = getOwnerSessionExpiresAt();
  setupAmaraInstall();
  await registerAmaraServiceWorker();
  await loadClientConfig();
  await refreshOwnerAuthorization();
  applyViewerMode();
  if (ownerAuthorized) {
    ensureOwnerSessionTimer();
    await loadConnectedApps();
  } else {
    stopOwnerSessionTimer();
  }
}

initializeViewerAccess();
</script>
</body>
</html>
    '''


def main():
  import uvicorn

  uvicorn.run(
    "app:app",
    host=os.getenv("HOST", "0.0.0.0"),
    port=int(os.getenv("PORT", "8000")),
    reload=os.getenv("RELOAD", "false").lower() == "true",
  )


if __name__ == "__main__":
  main()
