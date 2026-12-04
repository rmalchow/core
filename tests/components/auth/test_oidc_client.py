"""Tests for the OpenID Connect protocol client."""

import base64
from collections.abc import Callable
from dataclasses import replace
import hashlib
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, urlsplit

import aiohttp
from cryptography.hazmat.primitives.asymmetric import rsa
import pytest
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMocker

from homeassistant.components.auth import oidc_client
from homeassistant.components.auth.oidc_client import OidcError, OidcKeys
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from . import (
    OIDC_CLIENT_ID,
    OIDC_DISCOVERY,
    OIDC_ISSUER,
    OIDC_JWKS_URI,
    OIDC_METADATA_URL,
    OIDC_TOKEN_ENDPOINT,
    OIDC_USERINFO_ENDPOINT,
    oidc_id_token,
    oidc_jwks,
    oidc_private_key,
)

NONCE = "nonce-1"
METADATA = oidc_client.OidcMetadata(
    issuer=OIDC_ISSUER,
    authorization_endpoint=f"{OIDC_ISSUER}/authorize?tenant=t1",
    token_endpoint=OIDC_TOKEN_ENDPOINT,
    jwks_uri=OIDC_JWKS_URI,
    userinfo_endpoint=OIDC_USERINFO_ENDPOINT,
)


@pytest.fixture(scope="module")
def key() -> rsa.RSAPrivateKey:
    """Return the IdP's signing key."""
    return oidc_private_key()


@pytest.fixture
def session(hass: HomeAssistant) -> aiohttp.ClientSession:
    """Return the mocked client session."""
    return async_get_clientsession(hass)


async def test_discover(
    aioclient_mock: AiohttpClientMocker, session: aiohttp.ClientSession
) -> None:
    """Test reading the discovery document."""
    aioclient_mock.get(OIDC_METADATA_URL, json=OIDC_DISCOVERY)

    metadata = await oidc_client.async_discover(session, OIDC_METADATA_URL)

    assert metadata == oidc_client.OidcMetadata(
        issuer=OIDC_ISSUER,
        authorization_endpoint=f"{OIDC_ISSUER}/authorize",
        token_endpoint=OIDC_TOKEN_ENDPOINT,
        jwks_uri=OIDC_JWKS_URI,
        userinfo_endpoint=OIDC_USERINFO_ENDPOINT,
        token_endpoint_auth_methods=("client_secret_basic", "none"),
        iss_parameter_supported=True,
    )


@pytest.mark.parametrize(
    ("document", "status", "match"),
    [
        pytest.param(
            {**OIDC_DISCOVERY, "issuer": "https://other.example.com"},
            HTTPStatus.OK,
            "does not match",
            id="issuer_mismatch",
        ),
        pytest.param(
            {**OIDC_DISCOVERY, "issuer": None},
            HTTPStatus.OK,
            "no issuer",
            id="no_issuer",
        ),
        pytest.param(
            {**OIDC_DISCOVERY, "jwks_uri": None},
            HTTPStatus.OK,
            "jwks_uri",
            id="missing_field",
        ),
        pytest.param(
            {**OIDC_DISCOVERY, "token_endpoint": "http://idp.example.com/token"},
            HTTPStatus.OK,
            "token_endpoint",
            id="http_url",
        ),
        pytest.param(["not", "an", "object"], HTTPStatus.OK, "JSON object", id="list"),
        pytest.param({}, HTTPStatus.NOT_FOUND, "HTTP 404", id="not_found"),
    ],
)
async def test_discover_invalid(
    aioclient_mock: AiohttpClientMocker,
    session: aiohttp.ClientSession,
    document: Any,
    status: HTTPStatus,
    match: str,
) -> None:
    """Test discovery documents that are refused."""
    aioclient_mock.get(OIDC_METADATA_URL, json=document, status=status)

    with pytest.raises(OidcError, match=match):
        await oidc_client.async_discover(session, OIDC_METADATA_URL)


async def test_discover_network_error(
    aioclient_mock: AiohttpClientMocker, session: aiohttp.ClientSession
) -> None:
    """Test discovery when the provider cannot be reached."""
    aioclient_mock.get(OIDC_METADATA_URL, exc=aiohttp.ClientError())

    with pytest.raises(OidcError, match="ClientError"):
        await oidc_client.async_discover(session, OIDC_METADATA_URL)


def test_pkce_and_authorize_url() -> None:
    """Test the PKCE pair and the authorize URL."""
    verifier, challenge = oidc_client.generate_pkce()
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    assert challenge == expected.rstrip(b"=").decode()

    url = oidc_client.build_authorize_url(
        METADATA, OIDC_CLIENT_ID, "https://ha/cb", "openid groups", "s", "n", challenge
    )

    parts = urlsplit(url)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == f"{OIDC_ISSUER}/authorize"
    assert parse_qs(parts.query) == {
        "tenant": ["t1"],
        "response_type": ["code"],
        "client_id": [OIDC_CLIENT_ID],
        "redirect_uri": ["https://ha/cb"],
        "scope": ["openid groups"],
        "state": ["s"],
        "nonce": ["n"],
        "code_challenge": [challenge],
        "code_challenge_method": ["S256"],
    }


@pytest.mark.parametrize(
    ("secret", "methods", "authorization", "form_extra"),
    [
        pytest.param(
            "s3cr:t",
            ("client_secret_basic",),
            "Basic " + base64.b64encode(b"home-assistant:s3cr%3At").decode(),
            {},
            id="basic",
        ),
        pytest.param(
            "s3cr:t",
            ("client_secret_post",),
            None,
            {"client_id": OIDC_CLIENT_ID, "client_secret": "s3cr:t"},
            id="post",
        ),
        pytest.param(
            None, ("none",), None, {"client_id": OIDC_CLIENT_ID}, id="public_client"
        ),
    ],
)
async def test_exchange_code(
    aioclient_mock: AiohttpClientMocker,
    session: aiohttp.ClientSession,
    secret: str | None,
    methods: tuple[str, ...],
    authorization: str | None,
    form_extra: dict[str, str],
) -> None:
    """Test the token request for each client authentication method."""
    aioclient_mock.post(
        OIDC_TOKEN_ENDPOINT, json={"id_token": "t", "access_token": "a"}
    )
    metadata = replace(METADATA, token_endpoint_auth_methods=methods)

    result = await oidc_client.async_exchange_code(
        session, metadata, OIDC_CLIENT_ID, secret, "code-1", "https://ha/cb", "v1"
    )

    assert result == {"id_token": "t", "access_token": "a"}
    _, _, data, headers = aioclient_mock.mock_calls[0]
    assert data == {
        "grant_type": "authorization_code",
        "code": "code-1",
        "redirect_uri": "https://ha/cb",
        "code_verifier": "v1",
        **form_extra,
    }
    assert headers.get("Authorization") == authorization


@pytest.mark.parametrize(
    ("response", "status", "match"),
    [
        pytest.param(
            {"error": "invalid_grant", "error_description": "code=secret"},
            HTTPStatus.BAD_REQUEST,
            "HTTP 400: invalid_grant",
            id="error",
        ),
        pytest.param(
            {"access_token": "a"}, HTTPStatus.OK, "no id_token", id="no_id_token"
        ),
        pytest.param(["x"], HTTPStatus.OK, "JSON object", id="not_object"),
    ],
)
async def test_exchange_code_refused(
    aioclient_mock: AiohttpClientMocker,
    session: aiohttp.ClientSession,
    response: Any,
    status: HTTPStatus,
    match: str,
) -> None:
    """Test token responses that are refused."""
    aioclient_mock.post(OIDC_TOKEN_ENDPOINT, json=response, status=status)

    with pytest.raises(OidcError, match=match) as err:
        await oidc_client.async_exchange_code(
            session, METADATA, OIDC_CLIENT_ID, "x", "c", "https://ha/cb", "v"
        )
    assert "secret" not in str(err.value)


async def test_verify_id_token(
    aioclient_mock: AiohttpClientMocker,
    session: aiohttp.ClientSession,
    key: rsa.RSAPrivateKey,
) -> None:
    """Test a valid id_token, and that the JWKS is fetched once."""
    aioclient_mock.get(OIDC_JWKS_URI, json=oidc_jwks(key))
    keys = OidcKeys(session, OIDC_JWKS_URI)

    for _ in range(2):
        claims = await oidc_client.async_verify_id_token(
            keys, METADATA, OIDC_CLIENT_ID, oidc_id_token(key, NONCE), NONCE
        )
        assert claims["sub"] == "subject-1"
        assert claims["groups"] == ["ha-admins"]

    assert aioclient_mock.call_count == 1


async def test_verify_id_token_without_kid(
    aioclient_mock: AiohttpClientMocker,
    session: aiohttp.ClientSession,
    key: rsa.RSAPrivateKey,
) -> None:
    """Test a token without kid is verified with the only key."""
    aioclient_mock.get(OIDC_JWKS_URI, json=oidc_jwks(key))

    claims = await oidc_client.async_verify_id_token(
        OidcKeys(session, OIDC_JWKS_URI),
        METADATA,
        OIDC_CLIENT_ID,
        oidc_id_token(key, NONCE, kid=None),
        NONCE,
    )

    assert claims["sub"] == "subject-1"


SHARED_SECRET = "shared-secret-that-is-32-bytes-x"


@pytest.mark.parametrize(
    ("make_token", "match"),
    [
        pytest.param(
            lambda key: oidc_id_token(None, NONCE, alg="none"),
            "algorithm none",
            id="alg_none",
        ),
        pytest.param(
            lambda key: oidc_id_token(SHARED_SECRET, NONCE, alg="HS256"),
            "algorithm HS256",
            id="hs256",
        ),
        pytest.param(
            lambda key: oidc_id_token(oidc_private_key(), NONCE),
            "InvalidSignatureError",
            id="bad_signature",
        ),
        pytest.param(
            lambda key: oidc_id_token(key, NONCE, iss="https://evil.example.com"),
            "InvalidIssuer",
            id="iss",
        ),
        pytest.param(
            lambda key: oidc_id_token(key, NONCE, aud="other-client"),
            "InvalidAudience",
            id="aud",
        ),
        pytest.param(
            lambda key: oidc_id_token(key, NONCE, aud=[OIDC_CLIENT_ID, "other"]),
            "azp",
            id="aud_list_no_azp",
        ),
        pytest.param(
            lambda key: oidc_id_token(key, NONCE, azp="other-client"),
            "azp",
            id="azp",
        ),
        pytest.param(
            lambda key: oidc_id_token(key, NONCE, exp=1000),
            "ExpiredSignature",
            id="expired",
        ),
        pytest.param(
            lambda key: oidc_id_token(key, NONCE, iat=None),
            "MissingRequiredClaim",
            id="no_iat",
        ),
        pytest.param(lambda key: oidc_id_token(key, "other"), "nonce", id="nonce"),
        pytest.param(lambda key: oidc_id_token(key, None), "nonce", id="no_nonce"),
        pytest.param(
            lambda key: oidc_id_token(key, NONCE, sub=""), "subject", id="empty_sub"
        ),
        pytest.param(
            lambda key: oidc_id_token(key, NONCE, kid="unknown"),
            "No signing key unknown",
            id="unknown_kid",
        ),
        pytest.param(lambda key: "not-a-jwt", "malformed", id="malformed"),
    ],
)
async def test_verify_id_token_refused(
    aioclient_mock: AiohttpClientMocker,
    session: aiohttp.ClientSession,
    key: rsa.RSAPrivateKey,
    make_token: Callable[[rsa.RSAPrivateKey], str],
    match: str,
) -> None:
    """Test id_tokens that are refused."""
    aioclient_mock.get(OIDC_JWKS_URI, json=oidc_jwks(key))

    with pytest.raises(OidcError, match=match):
        await oidc_client.async_verify_id_token(
            OidcKeys(session, OIDC_JWKS_URI),
            METADATA,
            OIDC_CLIENT_ID,
            make_token(key),
            NONCE,
        )


async def test_verify_id_token_rotated_key(
    aioclient_mock: AiohttpClientMocker,
    session: aiohttp.ClientSession,
    key: rsa.RSAPrivateKey,
) -> None:
    """Test an unknown kid makes the keys be fetched again."""
    new_key = oidc_private_key()
    aioclient_mock.get(OIDC_JWKS_URI, json=oidc_jwks(key))
    keys = OidcKeys(session, OIDC_JWKS_URI)
    await oidc_client.async_verify_id_token(
        keys, METADATA, OIDC_CLIENT_ID, oidc_id_token(key, NONCE), NONCE
    )
    aioclient_mock.clear_requests()
    aioclient_mock.get(OIDC_JWKS_URI, json=oidc_jwks(new_key, kid="key-2"))

    claims = await oidc_client.async_verify_id_token(
        keys,
        METADATA,
        OIDC_CLIENT_ID,
        oidc_id_token(new_key, NONCE, kid="key-2"),
        NONCE,
    )

    assert claims["sub"] == "subject-1"
    assert aioclient_mock.call_count == 1


async def test_jwks_without_usable_keys(
    aioclient_mock: AiohttpClientMocker,
    session: aiohttp.ClientSession,
    key: rsa.RSAPrivateKey,
) -> None:
    """Test a JWKS without usable keys."""
    aioclient_mock.get(OIDC_JWKS_URI, json={"keys": []})

    with pytest.raises(OidcError, match="no usable keys"):
        await oidc_client.async_verify_id_token(
            OidcKeys(session, OIDC_JWKS_URI),
            METADATA,
            OIDC_CLIENT_ID,
            oidc_id_token(key, NONCE),
            NONCE,
        )


async def test_userinfo(
    aioclient_mock: AiohttpClientMocker, session: aiohttp.ClientSession
) -> None:
    """Test fetching userinfo with the access token."""
    aioclient_mock.get(OIDC_USERINFO_ENDPOINT, json={"sub": "subject-1"})

    claims = await oidc_client.async_fetch_userinfo(session, METADATA, "access-1")

    assert claims == {"sub": "subject-1"}
    assert aioclient_mock.mock_calls[0][3] == {"Authorization": "Bearer access-1"}


async def test_userinfo_refused(
    aioclient_mock: AiohttpClientMocker, session: aiohttp.ClientSession
) -> None:
    """Test userinfo errors."""
    aioclient_mock.get(OIDC_USERINFO_ENDPOINT, text="<html>")

    with pytest.raises(OidcError, match="ValueError|JSON"):
        await oidc_client.async_fetch_userinfo(session, METADATA, "access-1")
    with pytest.raises(OidcError, match="no userinfo endpoint"):
        await oidc_client.async_fetch_userinfo(
            session, replace(METADATA, userinfo_endpoint=None), "access-1"
        )
