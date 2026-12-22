"""
Local couple-account authentication.

Ported from counselling_agent v0.4 (agent/auth.py). The account is now a
couple (one shared login, per SPEC), so register() also takes both
partners' display names.

Passwords are hashed with argon2id (argon2-cffi), the current OWASP
default. hash() generates a random salt and encodes salt + cost
parameters into the stored string, so there is no separate salt column,
and verify() re-derives from that string with a constant-time compare.
This is local, single-machine auth (no tokens or sessions); the hashing
part is what you'd keep if this sat behind a real API.
"""

import hashlib
import re
import secrets
from datetime import UTC, datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

from app.memory import db

_hasher = PasswordHasher()

USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
MAX_NAME_LEN = 40


class AuthError(Exception):
    pass


def validate_username(username: str):
    if not USERNAME_RE.match(username or ""):
        raise AuthError(
            "Username must be 3-32 characters: letters, numbers, '.', '_', '-' only."
        )


def validate_password(password: str):
    if not password or len(password) < 8:
        raise AuthError("Password must be at least 8 characters.")


def validate_partner_names(partner_a_name: str, partner_b_name: str) -> tuple[str, str]:
    """Both names required, and they must differ (ignoring case): the CLI
    lets a turn start with a name prefix like "Jordan:", so two identical
    names would make the speaker ambiguous. Returns the stripped names."""
    a, b = (partner_a_name or "").strip(), (partner_b_name or "").strip()
    if not a or not b:
        raise AuthError("Both partners' names are required.")
    if len(a) > MAX_NAME_LEN or len(b) > MAX_NAME_LEN:
        raise AuthError(f"Names must be at most {MAX_NAME_LEN} characters.")
    if a.casefold() == b.casefold():
        raise AuthError("Partners' names must be different so turns can be told apart.")
    return a, b


def register(username: str, password: str, partner_a_name: str, partner_b_name: str) -> int:
    """Create a couple account. Returns couple_id."""
    validate_username(username)
    validate_password(password)
    a, b = validate_partner_names(partner_a_name, partner_b_name)
    if db.get_couple_by_username(username):
        raise AuthError(f"Username '{username}' is already taken.")
    return db.create_couple(username, _hasher.hash(password), a, b)


def login(username: str, password: str) -> int:
    """Returns couple_id, or raises AuthError."""
    couple = db.get_couple_by_username(username)
    if not couple:
        # Same message as a wrong password: don't reveal which part was wrong.
        raise AuthError("Incorrect username or password.")
    try:
        _hasher.verify(couple["password_hash"], password)
    except (VerifyMismatchError, InvalidHashError) as e:
        raise AuthError("Incorrect username or password.") from e
    return couple["id"]


# --- per-partner logins (web app) ---
#
# The couple account above stays: the CLI uses it, and it's what a partner
# types once to JOIN the couple from their own device. After that each
# partner logs in as themselves with their own password. Knowing who is on
# which device is what lets the server, not a typed prefix, say who spoke,
# and what makes a private channel per partner possible later.

TOKEN_DAYS = 30


def role_for_name(couple_id: int, name: str) -> str:
    """'partner_a' or 'partner_b' for a display name (case-insensitive)."""
    names = db.get_partner_names(couple_id) or {}
    for role, partner_name in names.items():
        if partner_name.casefold() == (name or "").strip().casefold():
            return role
    raise AuthError("That name isn't one of the two partners on this account.")


def _check_couple_password(username: str, couple_password: str) -> int:
    return login(username, couple_password)


def register_web(username: str, couple_password: str, my_name: str,
                 partner_name: str, my_password: str) -> tuple[int, str]:
    """Create the couple account from one device and give its creator their
    own login. The creator is partner_a. Returns (couple_id, role)."""
    validate_password(my_password)
    couple_id = register(username, couple_password, my_name, partner_name)
    db.create_partner_login(couple_id, "partner_a", _hasher.hash(my_password))
    return couple_id, "partner_a"


def join(username: str, couple_password: str, my_name: str, my_password: str) -> tuple[int, str]:
    """A partner sets up their own login on an existing couple account. Needs
    the couple password, once. Fails if that partner already has a login, so
    nobody can take over the other person's login with the couple password."""
    validate_password(my_password)
    couple_id = _check_couple_password(username, couple_password)
    role = role_for_name(couple_id, my_name)
    if db.get_partner_login(couple_id, role):
        raise AuthError("That partner already has their own login. Log in instead.")
    db.create_partner_login(couple_id, role, _hasher.hash(my_password))
    return couple_id, role


def partner_login(username: str, my_name: str, my_password: str) -> tuple[int, str]:
    """Returns (couple_id, role), or raises AuthError with one generic message."""
    generic = AuthError("Incorrect username, name or password.")
    couple = db.get_couple_by_username(username or "")
    if not couple:
        raise generic
    try:
        role = role_for_name(couple["id"], my_name)
    except AuthError as e:
        raise generic from e
    record = db.get_partner_login(couple["id"], role)
    if not record:
        raise AuthError("No login yet for that partner. Use 'Join' with the couple password.")
    try:
        _hasher.verify(record["password_hash"], my_password or "")
    except (VerifyMismatchError, InvalidHashError) as e:
        raise generic from e
    return couple["id"], role


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_token(couple_id: int, role: str) -> str:
    """A random bearer token for a browser cookie. Only its hash is stored."""
    token = secrets.token_urlsafe(32)
    expires = (datetime.now(UTC) + timedelta(days=TOKEN_DAYS)).isoformat()
    db.save_token(_token_hash(token), couple_id, role, expires)
    return token


def resolve_token(token: str | None) -> tuple[int, str] | None:
    """(couple_id, role) for a live token, else None. Expired tokens are deleted."""
    if not token:
        return None
    record = db.get_token(_token_hash(token))
    if not record:
        return None
    if datetime.fromisoformat(record["expires_at"]) <= datetime.now(UTC):
        db.delete_token(record["token_hash"])
        return None
    if not db.get_partner_names(record["couple_id"]):
        return None
    return record["couple_id"], record["role"]


def revoke_token(token: str | None):
    if token:
        db.delete_token(_token_hash(token))
