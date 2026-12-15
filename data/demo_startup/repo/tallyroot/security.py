"""Transport security and password handling."""

import ssl

from fastapi import Request
from fastapi.responses import RedirectResponse
from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def tls_context(certfile: str, keyfile: str) -> ssl.SSLContext:
    """TLS 1.2+ for data in transit. Data at rest is stored in plain Postgres columns."""
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile, keyfile)
    return ctx


async def enforce_https(request: Request, call_next):
    if request.headers.get("x-forwarded-proto", "https") != "https":
        return RedirectResponse(str(request.url.replace(scheme="https")), status_code=301)
    return await call_next(request)


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    return pwd_context.verify(password, hashed)
