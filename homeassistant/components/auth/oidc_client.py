"""OpenID Connect relying party protocol, without Home Assistant flows or views."""

import asyncio
import base64
from dataclasses import dataclass
import hashlib
import hmac
import secrets
from typing import Any
from urllib.parse import quote

import aiohttp
import jwt
from yarl import URL

DISCOVERY_SUFFIX = "/.well-known/openid-configuration"
TIMEOUT = aiohttp.ClientTimeout(total=10)
LEEWAY = 60

# Symmetric algorithms would let anyone holding the client secret sign tokens.
ALLOWED_ALGORITHMS = frozenset(
    {
        "RS256",
        "RS384",
        "RS512",
        "PS256",
        "PS384",
        "PS512",
        "ES256",
        "ES384",
        "ES512",
        "EdDSA",
    }
)


class OidcError(Exception):
    """An OIDC protocol step failed; the message never contains secrets or tokens."""


@dataclass(frozen=True, slots=True)
class OidcMetadata:
    """Endpoints and capabilities of an identity provider."""

    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    userinfo_endpoint: str | None = None
    token_endpoint_auth_methods: tuple[str, ...] = ("client_secret_basic",)
    iss_parameter_supported: bool = False


def _https(value: Any, name: str) -> str:
    if not isinstance(value, str) or URL(value).scheme != "https":
        raise OidcError(f"Metadata field {name} is not an https URL")
    return value


async def _async_get_json(
    session: aiohttp.ClientSession, url: str, **kwargs: Any
) -> dict[str, Any]:
    try:
        async with session.get(url, timeout=TIMEOUT, **kwargs) as resp:
            if resp.status != 200:
                raise OidcError(f"{url} answered HTTP {resp.status}")
            data = await resp.json(content_type=None)
    except (aiohttp.ClientError, TimeoutError, ValueError) as err:
        raise OidcError(f"Request to {url} failed: {type(err).__name__}") from err
    if not isinstance(data, dict):
        raise OidcError(f"{url} did not return a JSON object")
    return data


async def async_discover(
    session: aiohttp.ClientSession, metadata_url: str
) -> OidcMetadata:
    """Fetch and validate the provider's discovery document."""
    doc = await _async_get_json(session, metadata_url)
    issuer = doc.get("issuer")
    if not isinstance(issuer, str) or not issuer:
        raise OidcError("Metadata has no issuer")
    # OIDC Discovery 4.3: the issuer is the URL the document was fetched from.
    if metadata_url.endswith(DISCOVERY_SUFFIX) and issuer.rstrip("/") != (
        metadata_url.removesuffix(DISCOVERY_SUFFIX).rstrip("/")
    ):
        raise OidcError(f"Metadata issuer {issuer} does not match {metadata_url}")
    userinfo = doc.get("userinfo_endpoint")
    methods = doc.get("token_endpoint_auth_methods_supported")
    return OidcMetadata(
        issuer=issuer,
        authorization_endpoint=_https(
            doc.get("authorization_endpoint"), "authorization_endpoint"
        ),
        token_endpoint=_https(doc.get("token_endpoint"), "token_endpoint"),
        jwks_uri=_https(doc.get("jwks_uri"), "jwks_uri"),
        userinfo_endpoint=(
            None if userinfo is None else _https(userinfo, "userinfo_endpoint")
        ),
        token_endpoint_auth_methods=(
            tuple(methods) if isinstance(methods, list) else ("client_secret_basic",)
        ),
        iss_parameter_supported=doc.get(
            "authorization_response_iss_parameter_supported"
        )
        is True,
    )


def generate_pkce() -> tuple[str, str]:
    """Return a PKCE verifier and its S256 challenge."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode()).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def build_authorize_url(
    metadata: OidcMetadata,
    client_id: str,
    redirect_uri: str,
    scope: str,
    state: str,
    nonce: str,
    code_challenge: str,
) -> str:
    """Return the URL that sends the browser to the provider."""
    return str(
        URL(metadata.authorization_endpoint).update_query(
            response_type="code",
            client_id=client_id,
            redirect_uri=redirect_uri,
            scope=scope,
            state=state,
            nonce=nonce,
            code_challenge=code_challenge,
            code_challenge_method="S256",
        )
    )


async def async_exchange_code(
    session: aiohttp.ClientSession,
    metadata: OidcMetadata,
    client_id: str,
    client_secret: str | None,
    code: str,
    redirect_uri: str,
    verifier: str,
) -> dict[str, Any]:
    """Exchange an authorization code at the token endpoint."""
    form = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "code_verifier": verifier,
    }
    headers = {}
    if client_secret is None:
        form["client_id"] = client_id
    elif (
        "client_secret_basic" not in metadata.token_endpoint_auth_methods
        and "client_secret_post" in metadata.token_endpoint_auth_methods
    ):
        form["client_id"] = client_id
        form["client_secret"] = client_secret
    else:
        # RFC 6749 2.3.1: both parts are form-urlencoded before Basic encoding.
        headers["Authorization"] = aiohttp.encode_basic_auth(
            quote(client_id, safe=""), quote(client_secret, safe="")
        )
    try:
        async with session.post(
            metadata.token_endpoint, data=form, headers=headers, timeout=TIMEOUT
        ) as resp:
            data = await resp.json(content_type=None)
            status = resp.status
    except (aiohttp.ClientError, TimeoutError, ValueError) as err:
        raise OidcError(f"Token request failed: {type(err).__name__}") from err
    if not isinstance(data, dict):
        raise OidcError("Token endpoint did not return a JSON object")
    if status != 200:
        raise OidcError(f"Token endpoint answered HTTP {status}: {data.get('error')}")
    if not isinstance(data.get("id_token"), str):
        raise OidcError("Token response has no id_token")
    return data


class OidcKeys:
    """The provider's signing keys, fetched on demand and refetched on rotation."""

    def __init__(self, session: aiohttp.ClientSession, jwks_uri: str) -> None:
        """Initialize the key cache."""
        self._session = session
        self._jwks_uri = jwks_uri
        self._keys: list[jwt.PyJWK] | None = None
        self._lock = asyncio.Lock()

    async def _async_fetch(self) -> list[jwt.PyJWK]:
        data = await _async_get_json(self._session, self._jwks_uri)
        try:
            keyset = jwt.PyJWKSet.from_dict(data)
        except jwt.PyJWTError as err:
            raise OidcError("JWKS contains no usable keys") from err
        return [key for key in keyset.keys if key.public_key_use in (None, "sig")]

    @staticmethod
    def _find(keys: list[jwt.PyJWK], kid: str | None) -> jwt.PyJWK | None:
        if kid is None:
            return keys[0] if len(keys) == 1 else None
        return next((key for key in keys if key.key_id == kid), None)

    async def async_get_key(self, kid: str | None) -> jwt.PyJWK:
        """Return the signing key with this id."""
        async with self._lock:
            if (
                self._keys is not None
                and (key := self._find(self._keys, kid)) is not None
            ):
                return key
            self._keys = await self._async_fetch()
            if (key := self._find(self._keys, kid)) is None:
                raise OidcError(f"No signing key {kid} in JWKS")
            return key


async def async_verify_id_token(
    keys: OidcKeys,
    metadata: OidcMetadata,
    client_id: str,
    id_token: str,
    nonce: str,
) -> dict[str, Any]:
    """Verify an id_token and return its claims."""
    try:
        header = jwt.get_unverified_header(id_token)
    except jwt.PyJWTError as err:
        raise OidcError("id_token is malformed") from err
    alg = header.get("alg")
    if alg not in ALLOWED_ALGORITHMS:
        raise OidcError(f"id_token algorithm {alg} is not allowed")
    key = await keys.async_get_key(header.get("kid"))
    try:
        claims: dict[str, Any] = jwt.decode(
            id_token,
            key=key,
            algorithms=[alg],
            audience=client_id,
            issuer=metadata.issuer,
            leeway=LEEWAY,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
    except jwt.PyJWTError as err:
        raise OidcError(f"id_token rejected: {type(err).__name__}") from err

    aud = claims["aud"]
    azp = claims.get("azp")
    if (isinstance(aud, list) and len(aud) > 1 and azp is None) or (
        azp is not None and azp != client_id
    ):
        raise OidcError("id_token azp does not match the client")
    token_nonce = claims.get("nonce")
    if not isinstance(token_nonce, str) or not hmac.compare_digest(
        token_nonce.encode(), nonce.encode()
    ):
        raise OidcError("id_token nonce does not match")
    if not isinstance(claims["sub"], str) or not claims["sub"]:
        raise OidcError("id_token has no subject")
    return claims


async def async_fetch_userinfo(
    session: aiohttp.ClientSession, metadata: OidcMetadata, access_token: str
) -> dict[str, Any]:
    """Return the claims from the userinfo endpoint."""
    if metadata.userinfo_endpoint is None:
        raise OidcError("Provider has no userinfo endpoint")
    return await _async_get_json(
        session,
        metadata.userinfo_endpoint,
        headers={"Authorization": f"Bearer {access_token}"},
    )
