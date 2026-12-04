"""Tests for signing in with an OpenID Connect identity provider."""

import base64
from datetime import timedelta
import hashlib
from http import HTTPStatus
from typing import Any
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

from aiohttp.test_utils import TestClient
from cryptography.hazmat.primitives.asymmetric import rsa
from freezegun.api import FrozenDateTimeFactory
import probatio
import pytest
from pytest_homeassistant.common import (
    CLIENT_ID,
    CLIENT_REDIRECT_URI,
    ensure_auth_manager_loaded,
)
from pytest_homeassistant.test_util.aiohttp import (
    AiohttpClientMocker,
    AiohttpClientMockResponse,
)
from pytest_homeassistant.typing import ClientSessionGenerator
from yarl import URL

from homeassistant import auth
from homeassistant.auth.const import GROUP_ID_ADMIN, GROUP_ID_READ_ONLY, GROUP_ID_USER
from homeassistant.auth.models import TOKEN_TYPE_LONG_LIVED_ACCESS_TOKEN, User
from homeassistant.components.auth import oidc
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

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

from tests.test_util import mock_real_ip

PROVIDER_CONF: dict[str, Any] = {
    "name": "Example IdP",
    "client_id": OIDC_CLIENT_ID,
    "client_secret": "client-secret",
    "metadata_url": OIDC_METADATA_URL,
    "scope": "openid profile groups",
    "autoprovision": True,
    "group_mapping": {"ha-admins": GROUP_ID_ADMIN, "ha-users": GROUP_ID_USER},
    "max_session_age": "01:00:00",
}
HANDLER = ["oidc", "idp"]
CLIENT_STATE = "client-state"


@pytest.fixture(scope="module")
def key() -> rsa.RSAPrivateKey:
    """Return the IdP's signing key."""
    return oidc_private_key()


@pytest.fixture
def token_response() -> dict[str, Any]:
    """Return the answer the IdP's token endpoint gives next."""
    return {}


@pytest.fixture
def idp(
    aioclient_mock: AiohttpClientMocker,
    key: rsa.RSAPrivateKey,
    token_response: dict[str, Any],
) -> None:
    """Serve the IdP's discovery document, keys and token endpoint."""

    async def token(method: str, url: URL, data: Any) -> AiohttpClientMockResponse:
        return AiohttpClientMockResponse(method, url, json=token_response)

    aioclient_mock.get(OIDC_METADATA_URL, json=OIDC_DISCOVERY)
    aioclient_mock.get(OIDC_JWKS_URI, json=oidc_jwks(key))
    aioclient_mock.post(OIDC_TOKEN_ENDPOINT, side_effect=token)


async def _async_setup_auth(
    hass: HomeAssistant,
    provider_conf: dict[str, Any] | None = None,
    module_configs: list[dict[str, Any]] | None = None,
) -> None:
    hass.auth = await auth.auth_manager_from_config(
        hass, [{"type": "insecure_example", "users": []}], module_configs or []
    )
    ensure_auth_manager_loaded(hass.auth)
    assert await async_setup_component(
        hass, "auth", {"auth": {"oidc": {"idp": provider_conf or PROVIDER_CONF}}}
    )


async def _async_setup(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    provider_conf: dict[str, Any] | None = None,
    module_configs: list[dict[str, Any]] | None = None,
) -> TestClient:
    await _async_setup_auth(hass, provider_conf, module_configs)
    return await aiohttp_client(hass.http.app)


async def _async_start(client: TestClient) -> dict[str, str]:
    """Start a login and follow the redirect; return the IdP authorize query."""
    resp = await client.post(
        "/auth/login_flow",
        json={
            "client_id": CLIENT_ID,
            "handler": HANDLER,
            "redirect_uri": CLIENT_REDIRECT_URI,
        },
    )
    step = await resp.json()
    assert step["type"] == "external"
    assert step["url"] == f"/auth/oidc/redirect?flow_id={step['flow_id']}"

    resp = await client.get(
        step["url"],
        params={"client_id": CLIENT_ID, "state": CLIENT_STATE, "storeToken": "true"},
        allow_redirects=False,
    )
    assert resp.status == HTTPStatus.FOUND
    location = urlsplit(resp.headers["Location"])
    assert (
        f"{location.scheme}://{location.netloc}{location.path}"
        == (OIDC_DISCOVERY["authorization_endpoint"])
    )
    cookie = resp.cookies[oidc.COOKIE_NAME]
    assert cookie.value == step["flow_id"]
    assert cookie["httponly"]
    assert cookie["samesite"] == "Lax"
    assert cookie["path"] == "/auth/oidc"
    return {name: values[0] for name, values in parse_qs(location.query).items()}


async def _async_callback(
    client: TestClient,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
    authorize: dict[str, str],
    *,
    params: dict[str, str] | None = None,
    nonce: str | None = None,
    **claims: Any,
) -> Any:
    token_response.clear()
    token_response["id_token"] = oidc_id_token(
        key, nonce or authorize["nonce"], **claims
    )
    token_response["access_token"] = "access-1"
    return await client.get(
        "/auth/oidc/callback",
        params={
            "code": "idp-code",
            "state": authorize["state"],
            "iss": OIDC_ISSUER,
            **(params or {}),
        },
        allow_redirects=False,
    )


async def _async_login(
    client: TestClient,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
    authorize: dict[str, str] | None = None,
    **claims: Any,
) -> dict[str, Any]:
    """Sign in through the IdP and redeem the code; return the token response."""
    authorize = authorize or await _async_start(client)
    resp = await _async_callback(client, token_response, key, authorize, **claims)
    assert resp.status == HTTPStatus.FOUND
    location = urlsplit(resp.headers["Location"])
    assert location.geturl().startswith(f"{CLIENT_REDIRECT_URI}?")
    query = parse_qs(location.query)
    assert query["state"] == [CLIENT_STATE]
    assert query["storeToken"] == ["true"]

    resp = await client.post(
        "/auth/token",
        data={
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": query["code"][0],
        },
    )
    assert resp.status == HTTPStatus.OK
    return await resp.json()


async def _async_oidc_user(hass: HomeAssistant) -> User:
    users = [
        user
        for user in await hass.auth.async_get_users()
        if any(creds.auth_provider_type == "oidc" for creds in user.credentials)
    ]
    assert len(users) == 1
    return users[0]


@pytest.mark.parametrize(
    "conf",
    [
        pytest.param({"metadata_url": None}, id="no_endpoints"),
        pytest.param(
            {"token_endpoint": f"{OIDC_ISSUER}/token"}, id="metadata_and_endpoint"
        ),
        pytest.param(
            {
                "metadata_url": None,
                "issuer": OIDC_ISSUER,
                "authorization_endpoint": f"{OIDC_ISSUER}/authorize",
                "jwks_uri": OIDC_JWKS_URI,
            },
            id="incomplete_endpoints",
        ),
        pytest.param(
            {"metadata_url": "http://idp.example.com/.well-known/openid-configuration"},
            id="http",
        ),
        pytest.param({"scope": "profile email"}, id="no_openid_scope"),
        pytest.param({"client_secrett": "x"}, id="unknown_key"),
        pytest.param({"client_id": None}, id="no_client_id"),
        pytest.param({"max_session_age": "-01:00:00"}, id="negative_session_age"),
    ],
)
def test_schema_invalid(conf: dict[str, Any]) -> None:
    """Test configurations that are refused."""
    provider = {**PROVIDER_CONF, **conf}
    provider = {name: value for name, value in provider.items() if value is not None}

    with pytest.raises(probatio.Invalid):
        oidc.OIDC_SCHEMA({"idp": provider})


def test_schema_defaults() -> None:
    """Test the defaults and the explicit endpoint form."""
    conf = oidc.OIDC_SCHEMA(
        {
            "idp": {
                "client_id": OIDC_CLIENT_ID,
                "issuer": OIDC_ISSUER,
                "authorization_endpoint": f"{OIDC_ISSUER}/authorize",
                "token_endpoint": OIDC_TOKEN_ENDPOINT,
                "jwks_uri": OIDC_JWKS_URI,
            }
        }
    )["idp"]

    assert conf["scope"] == "openid profile email"
    assert conf["autoprovision"] is False
    assert conf["local_only"] is False
    assert conf["claims"] == {
        "name": "name",
        "username": "preferred_username",
        "groups": "groups",
    }
    assert conf["group_mapping"] == {}
    assert conf["max_session_age"] == timedelta(hours=24)


async def test_setup_skips_unknown_group(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test a provider mapping to an unknown group is not registered."""
    await _async_setup(
        hass,
        aiohttp_client,
        {**PROVIDER_CONF, "group_mapping": {"ha-admins": "system-admins"}},
    )

    assert hass.auth.get_auth_provider("oidc", "idp") is None
    assert "unknown groups system-admins" in caplog.text
    assert aioclient_mock.call_count == 0


@pytest.mark.usefixtures("idp")
async def test_login(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test the first login creates a user in the mapped group."""
    client = await _async_setup(hass, aiohttp_client)
    provider = hass.auth.get_auth_provider("oidc", "idp")
    assert provider is not None
    assert provider.name == "Example IdP"

    authorize = await _async_start(client)
    assert authorize["client_id"] == OIDC_CLIENT_ID
    assert authorize["scope"] == "openid profile groups"
    assert authorize["code_challenge_method"] == "S256"
    assert authorize["redirect_uri"] == str(client.make_url("/auth/oidc/callback"))

    tokens = await _async_login(client, token_response, key, authorize)

    form = next(
        data
        for method, _, data, _ in aioclient_mock.mock_calls
        if method.upper() == "POST"
    )
    assert form["redirect_uri"] == authorize["redirect_uri"]
    assert form["code"] == "idp-code"
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(form["code_verifier"].encode()).digest()
    )
    assert authorize["code_challenge"] == challenge.rstrip(b"=").decode()
    user = await _async_oidc_user(hass)
    assert user.name == "Alice"
    assert [group.id for group in user.groups] == [GROUP_ID_ADMIN]
    assert user.credentials[0].data == {"iss": OIDC_ISSUER, "sub": "subject-1"}
    assert hass.auth.async_get_refresh_token_by_token(tokens["refresh_token"])
    assert provider.flows == {}


@pytest.mark.usefixtures("idp")
async def test_login_syncs_existing_user(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test a later login updates name and group, keeping the same user."""
    client = await _async_setup(hass, aiohttp_client)
    await _async_login(client, token_response, key, groups=["ha-users"])
    user = await _async_oidc_user(hass)
    assert [group.id for group in user.groups] == [GROUP_ID_USER]

    await _async_login(
        client,
        token_response,
        key,
        name="Alice B.",
        preferred_username="alice2",
        groups=["ha-users", "ha-admins"],
    )

    assert await _async_oidc_user(hass) is user
    assert user.name == "Alice B."
    assert [group.id for group in user.groups] == [GROUP_ID_ADMIN]


@pytest.mark.usefixtures("idp")
async def test_login_keeps_owner_admin(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test the owner's group is never changed."""
    client = await _async_setup(hass, aiohttp_client)
    await _async_login(client, token_response, key)
    user = await _async_oidc_user(hass)
    user.is_owner = True

    await _async_login(client, token_response, key, name="Owner", groups=["ha-users"])

    assert user.name == "Owner"
    assert [group.id for group in user.groups] == [GROUP_ID_ADMIN]


@pytest.mark.usefixtures("idp")
async def test_default_group(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test the default group, and the username as fallback for the name."""
    aioclient_mock.get(OIDC_USERINFO_ENDPOINT, json={"sub": "subject-1"})
    client = await _async_setup(
        hass, aiohttp_client, {**PROVIDER_CONF, "default_group": GROUP_ID_READ_ONLY}
    )

    await _async_login(client, token_response, key, groups="ha-guests", name=None)

    user = await _async_oidc_user(hass)
    assert user.name == "alice"
    assert [group.id for group in user.groups] == [GROUP_ID_READ_ONLY]


@pytest.mark.parametrize(
    ("claims", "params", "reason", "counted"),
    [
        pytest.param({"groups": ["ha-guests"]}, {}, "not_allowed", True, id="no_group"),
        pytest.param({"nonce": "other"}, {}, "invalid_token", True, id="nonce"),
        pytest.param({"aud": "other"}, {}, "invalid_token", True, id="aud"),
        pytest.param({}, {"state": "forged"}, "invalid_state", True, id="state"),
        pytest.param(
            {}, {"iss": "https://evil.example.com"}, "invalid_state", True, id="iss"
        ),
        pytest.param({}, {"error": "access_denied"}, "idp_error", False, id="error"),
    ],
)
@pytest.mark.usefixtures("idp")
async def test_callback_refused(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
    claims: dict[str, Any],
    params: dict[str, str],
    reason: str,
    counted: bool,
) -> None:
    """Test refused callbacks show an error page and issue no code."""
    client = await _async_setup(hass, aiohttp_client)
    authorize = await _async_start(client)

    with patch(
        "homeassistant.components.auth.oidc.process_wrong_login", AsyncMock()
    ) as wrong_login:
        resp = await _async_callback(
            client, token_response, key, authorize, params=params, **claims
        )

    assert resp.status == HTTPStatus.FORBIDDEN
    assert resp.content_type == "text/html"
    assert oidc.ERROR_MESSAGES[reason] in await resp.text()
    assert wrong_login.called is counted
    assert not [
        user for user in await hass.auth.async_get_users() if not user.system_generated
    ]
    assert hass.auth.get_auth_provider("oidc", "idp").flows == {}


async def test_token_endpoint_error(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
    key: rsa.RSAPrivateKey,
) -> None:
    """Test a refused code exchange."""
    aioclient_mock.get(OIDC_METADATA_URL, json=OIDC_DISCOVERY)
    aioclient_mock.get(OIDC_JWKS_URI, json=oidc_jwks(key))
    client = await _async_setup(hass, aiohttp_client)
    authorize = await _async_start(client)
    aioclient_mock.post(
        OIDC_TOKEN_ENDPOINT,
        json={"error": "invalid_grant"},
        status=HTTPStatus.BAD_REQUEST,
    )

    resp = await client.get(
        "/auth/oidc/callback",
        params={"code": "c", "state": authorize["state"], "iss": OIDC_ISSUER},
        allow_redirects=False,
    )

    assert resp.status == HTTPStatus.FORBIDDEN
    assert oidc.ERROR_MESSAGES["idp_error"] in await resp.text()


@pytest.mark.usefixtures("idp")
async def test_not_linked(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test an unknown identity is refused without autoprovision."""
    client = await _async_setup(
        hass, aiohttp_client, {**PROVIDER_CONF, "autoprovision": False}
    )
    authorize = await _async_start(client)

    resp = await _async_callback(client, token_response, key, authorize)

    assert resp.status == HTTPStatus.FORBIDDEN
    assert oidc.ERROR_MESSAGES["not_linked"] in await resp.text()


@pytest.mark.usefixtures("idp")
async def test_callback_needs_matching_cookie(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test the callback is only accepted from the browser that was redirected."""
    client = await _async_setup(hass, aiohttp_client)
    authorize = await _async_start(client)
    client.session.cookie_jar.clear()

    resp = await _async_callback(client, token_response, key, authorize)
    assert resp.status == HTTPStatus.BAD_REQUEST

    client.session.cookie_jar.update_cookies({oidc.COOKIE_NAME: "other-flow"})
    resp = await _async_callback(client, token_response, key, authorize)
    assert resp.status == HTTPStatus.BAD_REQUEST


@pytest.mark.usefixtures("idp")
async def test_callback_only_once(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test a replayed callback is refused."""
    client = await _async_setup(hass, aiohttp_client)
    authorize = await _async_start(client)
    cookies = {
        oidc.COOKIE_NAME: client.session.cookie_jar.filter_cookies(
            client.make_url("/auth/oidc/callback")
        )[oidc.COOKIE_NAME].value
    }
    resp = await _async_callback(client, token_response, key, authorize)
    assert resp.status == HTTPStatus.FOUND

    client.session.cookie_jar.update_cookies(cookies)
    resp = await _async_callback(client, token_response, key, authorize)

    assert resp.status == HTTPStatus.BAD_REQUEST


@pytest.mark.usefixtures("idp")
async def test_redirect_refused(
    hass: HomeAssistant, aiohttp_client: ClientSessionGenerator
) -> None:
    """Test the redirect view's checks."""
    await _async_setup_auth(hass)
    set_ip = mock_real_ip(hass.http.app)
    set_ip("127.0.0.1")
    client = await aiohttp_client(hass.http.app)
    resp = await client.post(
        "/auth/login_flow",
        json={
            "client_id": CLIENT_ID,
            "handler": HANDLER,
            "redirect_uri": CLIENT_REDIRECT_URI,
        },
    )
    url = (await resp.json())["url"]

    resp = await client.get(
        "/auth/oidc/redirect", params={"flow_id": "unknown", "client_id": CLIENT_ID}
    )
    assert resp.status == HTTPStatus.NOT_FOUND
    resp = await client.get(url, params={"client_id": "not a url"})
    assert resp.status == HTTPStatus.BAD_REQUEST
    set_ip("192.168.1.99")
    resp = await client.get(url, params={"client_id": CLIENT_ID})
    assert resp.status == HTTPStatus.BAD_REQUEST
    set_ip("127.0.0.1")
    resp = await client.get(url, params={"client_id": CLIENT_ID}, allow_redirects=False)
    assert resp.status == HTTPStatus.FOUND
    resp = await client.get(url, params={"client_id": CLIENT_ID}, allow_redirects=False)
    assert resp.status == HTTPStatus.BAD_REQUEST


@pytest.mark.usefixtures("idp")
async def test_login_expired(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Test a callback after the flow lifetime is refused."""
    client = await _async_setup(hass, aiohttp_client)
    authorize = await _async_start(client)
    freezer.tick(timedelta(minutes=11))

    resp = await client.get(
        "/auth/oidc/callback",
        params={"code": "c", "state": authorize["state"], "iss": OIDC_ISSUER},
        allow_redirects=False,
        cookies={
            oidc.COOKIE_NAME: next(
                iter(hass.auth.get_auth_provider("oidc", "idp").flows)
            )
        },
    )

    assert resp.status == HTTPStatus.FORBIDDEN
    assert oidc.ERROR_MESSAGES["login_expired"] in await resp.text()


async def test_idp_unavailable(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Test the flow aborts when the metadata cannot be loaded."""
    aioclient_mock.get(OIDC_METADATA_URL, status=HTTPStatus.INTERNAL_SERVER_ERROR)
    client = await _async_setup(hass, aiohttp_client)

    resp = await client.post(
        "/auth/login_flow",
        json={
            "client_id": CLIENT_ID,
            "handler": HANDLER,
            "redirect_uri": CLIENT_REDIRECT_URI,
        },
    )

    assert (await resp.json())["reason"] == "idp_unavailable"


@pytest.mark.usefixtures("idp")
async def test_inactive_user_blocked(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test a deactivated user gets an error page instead of a code."""
    client = await _async_setup(hass, aiohttp_client)
    await _async_login(client, token_response, key)
    await hass.auth.async_deactivate_user(await _async_oidc_user(hass))
    authorize = await _async_start(client)

    resp = await _async_callback(client, token_response, key, authorize)

    assert resp.status == HTTPStatus.FORBIDDEN
    assert "Login blocked" in await resp.text()


@pytest.mark.usefixtures("idp")
async def test_userinfo_fallback(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test claims missing from the id_token are read from userinfo."""
    aioclient_mock.get(
        OIDC_USERINFO_ENDPOINT, json={"sub": "subject-1", "groups": ["ha-users"]}
    )
    client = await _async_setup(hass, aiohttp_client)

    await _async_login(client, token_response, key, groups=None)

    user = await _async_oidc_user(hass)
    assert [group.id for group in user.groups] == [GROUP_ID_USER]


@pytest.mark.usefixtures("idp")
async def test_userinfo_other_subject(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test userinfo for a different subject is refused."""
    aioclient_mock.get(
        OIDC_USERINFO_ENDPOINT, json={"sub": "subject-2", "groups": ["ha-admins"]}
    )
    client = await _async_setup(hass, aiohttp_client)
    authorize = await _async_start(client)

    resp = await _async_callback(client, token_response, key, authorize, groups=None)

    assert resp.status == HTTPStatus.FORBIDDEN
    assert oidc.ERROR_MESSAGES["invalid_token"] in await resp.text()


@pytest.mark.usefixtures("idp")
async def test_max_session_age(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Test sessions end after max_session_age; long-lived tokens do not."""
    client = await _async_setup(hass, aiohttp_client)
    tokens = await _async_login(client, token_response, key)
    user = await _async_oidc_user(hass)
    long_lived = await hass.auth.async_create_refresh_token(
        user,
        client_name="script",
        token_type=TOKEN_TYPE_LONG_LIVED_ACCESS_TOKEN,
        access_token_expiration=timedelta(days=3650),
    )
    refresh = {
        "grant_type": "refresh_token",
        "client_id": CLIENT_ID,
        "refresh_token": tokens["refresh_token"],
    }

    freezer.tick(timedelta(minutes=59))
    resp = await client.post("/auth/token", data=refresh)
    assert resp.status == HTTPStatus.OK

    freezer.tick(timedelta(minutes=2))
    resp = await client.post("/auth/token", data=refresh)
    assert resp.status == HTTPStatus.FORBIDDEN
    assert (await resp.json())["error"] == "access_denied"
    assert hass.auth.async_create_access_token(long_lived)


@pytest.mark.usefixtures("idp")
async def test_no_mfa_step(
    hass: HomeAssistant,
    aiohttp_client: ClientSessionGenerator,
    token_response: dict[str, Any],
    key: rsa.RSAPrivateKey,
) -> None:
    """Test HA's multi-factor modules are not asked for."""
    client = await _async_setup(
        hass,
        aiohttp_client,
        module_configs=[{"type": "insecure_example", "data": []}],
    )
    await _async_login(client, token_response, key)
    user = await _async_oidc_user(hass)
    await hass.auth.async_enable_user_mfa(user, "insecure_example", {"pin": "123456"})

    await _async_login(client, token_response, key)
