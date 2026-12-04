"""Tests for the auth component."""

import json
import time
from typing import Any

from cryptography.hazmat.primitives.asymmetric import rsa
import jwt
from jwt.algorithms import RSAAlgorithm
from pytest_homeassistant.common import ensure_auth_manager_loaded
from pytest_homeassistant.typing import ClientSessionGenerator

from homeassistant import auth
from homeassistant.components.auth import DOMAIN
from homeassistant.core import HomeAssistant
from homeassistant.helpers.typing import Undefined
from homeassistant.setup import async_setup_component

from tests.test_util import mock_real_ip

BASE_CONFIG = [
    {
        "name": "Example",
        "type": "insecure_example",
        "users": [
            {"username": "test-user", "password": "test-pass", "name": "Test Name"}
        ],
    }
]

EMPTY_CONFIG = []


async def async_setup_auth(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    provider_configs: list[dict[str, Any]] | Undefined = Undefined,
    module_configs: list[dict[str, Any]] | Undefined = Undefined,
    setup_api: bool = False,
    custom_ip: str | None = None,
):
    """Set up authentication and create an HTTP client."""
    hass.auth = await auth.auth_manager_from_config(
        hass,
        BASE_CONFIG if provider_configs is Undefined else provider_configs,
        EMPTY_CONFIG if module_configs is Undefined else module_configs,
    )
    ensure_auth_manager_loaded(hass.auth)
    await async_setup_component(hass, DOMAIN, {})
    if setup_api:
        await async_setup_component(hass, "api", {})
    if custom_ip:
        mock_real_ip(hass.http.app)(custom_ip)
    return await aiohttp_client(hass.http.app)


OIDC_ISSUER = "https://idp.example.com"
OIDC_METADATA_URL = f"{OIDC_ISSUER}/.well-known/openid-configuration"
OIDC_JWKS_URI = f"{OIDC_ISSUER}/jwks"
OIDC_TOKEN_ENDPOINT = f"{OIDC_ISSUER}/token"
OIDC_USERINFO_ENDPOINT = f"{OIDC_ISSUER}/userinfo"
OIDC_CLIENT_ID = "home-assistant"
OIDC_KID = "key-1"

OIDC_DISCOVERY = {
    "issuer": OIDC_ISSUER,
    "authorization_endpoint": f"{OIDC_ISSUER}/authorize",
    "token_endpoint": OIDC_TOKEN_ENDPOINT,
    "jwks_uri": OIDC_JWKS_URI,
    "userinfo_endpoint": OIDC_USERINFO_ENDPOINT,
    "token_endpoint_auth_methods_supported": ["client_secret_basic", "none"],
    "authorization_response_iss_parameter_supported": True,
}


def oidc_private_key() -> rsa.RSAPrivateKey:
    """Return a new RSA signing key."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def oidc_jwks(key: rsa.RSAPrivateKey, kid: str = OIDC_KID) -> dict[str, Any]:
    """Return a JWKS with the public part of the key."""
    jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    return {"keys": [{**jwk, "kid": kid, "use": "sig", "alg": "RS256"}]}


def oidc_id_token(
    key: rsa.RSAPrivateKey | str | None,
    nonce: str | None,
    *,
    alg: str = "RS256",
    kid: str | None = OIDC_KID,
    **claims: Any,
) -> str:
    """Return a signed id_token; claims override the defaults, None removes one."""
    now = int(time.time())
    payload = {
        "iss": OIDC_ISSUER,
        "sub": "subject-1",
        "aud": OIDC_CLIENT_ID,
        "exp": now + 300,
        "iat": now,
        "nonce": nonce,
        "name": "Alice",
        "preferred_username": "alice",
        "groups": ["ha-admins"],
    }
    payload.update(claims)
    payload = {name: value for name, value in payload.items() if value is not None}
    headers = {} if kid is None else {"kid": kid}
    return jwt.encode(payload, key, algorithm=alg, headers=headers)
