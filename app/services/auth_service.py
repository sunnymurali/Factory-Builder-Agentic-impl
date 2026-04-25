import logging
import os
import secrets
import string
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from jose import JWTError, jwt
from app.config.settings import get_config

logger = logging.getLogger(__name__)



# --- Config ---
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "change-me-in-production-use-a-long-random-string")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))


def _hash_password(plain: str) -> bytes:
    """Hash a password using bcrypt.
    
    Args:
        plain: The plain-text password to hash
        
    Returns:
        The hashed password as bytes
    """
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt())


def verify_password(plain: str, hashed: bytes) -> bool:
    """Verify a plain-text password against a bcrypt hash.
    
    Args:
        plain: The plain-text password to verify
        hashed: The bcrypt hash to verify against
        
    Returns:
        True if password matches, False otherwise
    """
    return bcrypt.checkpw(plain.encode(), hashed)

# --- Lazy-initialised user store (mirrors get_config() pattern) ---
_ALPHABET  = string.ascii_letters + string.digits
_USERS: dict[str, bytes] | None = None


def _get_users() -> dict[str, bytes]:
    """Get the in-memory user store, initializing it if necessary.
    
    Returns:
        Dictionary mapping usernames to hashed passwords
    """
    global _USERS
    if _USERS is None:        
        get_config()
        username = os.getenv("AUTH_USERNAME") or secrets.token_hex(16)
        password = os.getenv("AUTH_PASSWORD") or "".join(secrets.choice(_ALPHABET) for _ in range(16))
        if not os.getenv("AUTH_USERNAME") or not os.getenv("AUTH_PASSWORD"):
            logger.warning("AUTH_USERNAME/AUTH_PASSWORD not set — generated: username=%s password=%s", username, password)
        _USERS = {username: _hash_password(password)}
    return _USERS



def authenticate_user(username: str, password: str) -> bool:
    """Authenticate a user against the in-memory user store.
    
    Args:
        username: The username to authenticate
        password: The plain-text password to verify
        
    Returns:
        True if authentication succeeds, False otherwise
    """
    hashed = _get_users().get(username)
    if not hashed:
        return False
    return verify_password(password, hashed)


def create_access_token(username: str, expires_delta: Optional[timedelta] = None) -> str:
    """Create a JWT access token for a user."""
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload = {"sub": username, "exp": expire}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> Optional[str]:
    """Returns username if token is valid, else None."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload.get("sub")
    except JWTError:
        return None
