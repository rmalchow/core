"""Sign in with an OpenID Connect identity provider.

The login flow returns an external step to /auth/oidc/redirect, which binds the
browser with a cookie and sends it to the provider. The provider returns to
/auth/oidc/callback, which finishes the flow like any other login and redirects
to the client with an authorization code.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
from html import escape
from http import HTTPStatus
from ipaddress import ip_address
import logging
import secrets
from typing import TYPE_CHECKING, Any, cast, override
from urllib.parse import urlparse

from aiohttp import web
import probatio
from yarl import URL

from homeassistant import data_entry_flow
from homeassistant.auth import InvalidAuthError
from homeassistant.auth.models import (
    AuthFlowContext,
    AuthFlowResult,
    Credentials,
    RefreshToken,
    UserMeta,
)
from homeassistant.auth.providers import AuthProvider, LoginFlow
from homeassistant.components.http import KEY_HASS, HomeAssistantView
from homeassistant.components.http.ban import process_wrong_login
from homeassistant.const import CONF_ID, CONF_NAME, CONF_TYPE
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.util import dt as dt_util
from homeassistant.util.hass_dict import HassKey

from . import indieauth, login_flow, oidc_client
from .oidc_client import OidcError, OidcKeys, OidcMetadata

if TYPE_CHECKING:
    from . import StoreResultType

_LOGGER = logging.getLogger(__name__)

PROVIDER_TYPE = "oidc"
REDIRECT_PATH = "/auth/oidc/redirect"
CALLBACK_PATH = "/auth/oidc/callback"
COOKIE_NAME = "ha_oidc_flow"
FLOW_LIFETIME = timedelta(minutes=10)
# Authorization codes expire after 10 minutes, so their user meta is not needed after that.
PENDING_META_LIFETIME = timedelta(minutes=10)

CONF_CLIENT_ID = "client_id"
CONF_CLIENT_SECRET = "client_secret"
CONF_METADATA_URL = "metadata_url"
CONF_ISSUER = "issuer"
CONF_AUTHORIZATION_ENDPOINT = "authorization_endpoint"
CONF_TOKEN_ENDPOINT = "token_endpoint"
CONF_JWKS_URI = "jwks_uri"
CONF_USERINFO_ENDPOINT = "userinfo_endpoint"
CONF_SCOPE = "scope"
CONF_AUTOPROVISION = "autoprovision"
CONF_LOCAL_ONLY = "local_only"
CONF_CLAIMS = "claims"
CONF_CLAIM_NAME = "name"
CONF_CLAIM_USERNAME = "username"
CONF_CLAIM_GROUPS = "groups"
CONF_GROUP_MAPPING = "group_mapping"
CONF_DEFAULT_GROUP = "default_group"
CONF_MAX_SESSION_AGE = "max_session_age"

ENDPOINT_KEYS = (
    CONF_ISSUER,
    CONF_AUTHORIZATION_ENDPOINT,
    CONF_TOKEN_ENDPOINT,
    CONF_JWKS_URI,
)

# Reasons caused by the request or the person; they count as failed logins.
WRONG_LOGIN_REASONS = {"invalid_state", "invalid_token", "not_allowed", "not_linked"}

ERROR_MESSAGES = {
    "idp_error": "The identity provider did not complete the sign-in.",
    "idp_unavailable": "The identity provider cannot be reached.",
    "invalid_state": (
        "This answer does not belong to a sign-in started in this browser."
    ),
    "invalid_token": "The answer of the identity provider could not be verified.",
    "login_expired": "The sign-in took too long.",
    "not_allowed": "Your account may not sign in to Home Assistant.",
    "not_linked": "Your account is not linked to a Home Assistant user.",
}

DATA_OIDC_PROVIDERS: HassKey[list[OidcAuthProvider]] = HassKey("auth_oidc_providers")


def _https_url(value: Any) -> str:
    url = cv.url(value)
    if urlparse(url).scheme != "https":
        raise probatio.Invalid("must be an https URL")
    return url


def _scope(value: Any) -> str:
    scope = cv.string(value)
    if "openid" not in scope.split():
        raise probatio.Invalid("scope must contain openid")
    return scope


def _endpoints(conf: dict[str, Any]) -> dict[str, Any]:
    explicit = [key for key in (*ENDPOINT_KEYS, CONF_USERINFO_ENDPOINT) if key in conf]
    if CONF_METADATA_URL in conf and explicit:
        raise probatio.Invalid(
            f"{CONF_METADATA_URL} cannot be combined with {', '.join(explicit)}"
        )
    if CONF_METADATA_URL not in conf and any(key not in conf for key in ENDPOINT_KEYS):
        raise probatio.Invalid(
            f"either {CONF_METADATA_URL} or all of {', '.join(ENDPOINT_KEYS)} are required"
        )
    return conf


PROVIDER_SCHEMA = probatio.All(
    probatio.Schema(
        {
            probatio.Optional(CONF_NAME): cv.string,
            probatio.Required(CONF_CLIENT_ID): cv.string,
            probatio.Optional(CONF_CLIENT_SECRET): cv.string,
            probatio.Optional(CONF_METADATA_URL): _https_url,
            probatio.Optional(CONF_ISSUER): _https_url,
            probatio.Optional(CONF_AUTHORIZATION_ENDPOINT): _https_url,
            probatio.Optional(CONF_TOKEN_ENDPOINT): _https_url,
            probatio.Optional(CONF_JWKS_URI): _https_url,
            probatio.Optional(CONF_USERINFO_ENDPOINT): _https_url,
            probatio.Optional(CONF_SCOPE, default="openid profile email"): _scope,
            probatio.Optional(CONF_AUTOPROVISION, default=False): cv.boolean,
            probatio.Optional(CONF_LOCAL_ONLY, default=False): cv.boolean,
            probatio.Optional(CONF_CLAIMS, default={}): probatio.Schema(
                {
                    probatio.Optional(CONF_CLAIM_NAME, default="name"): cv.string,
                    probatio.Optional(
                        CONF_CLAIM_USERNAME, default="preferred_username"
                    ): cv.string,
                    probatio.Optional(CONF_CLAIM_GROUPS, default="groups"): cv.string,
                }
            ),
            probatio.Optional(CONF_GROUP_MAPPING, default={}): {cv.string: cv.string},
            probatio.Optional(CONF_DEFAULT_GROUP): cv.string,
            probatio.Optional(
                CONF_MAX_SESSION_AGE, default=timedelta(hours=24)
            ): cv.positive_time_period,
        }
    ),
    _endpoints,
)

OIDC_SCHEMA = probatio.Schema({cv.slug: PROVIDER_SCHEMA})


async def async_setup(
    hass: HomeAssistant, conf: dict[str, dict[str, Any]], store_result: StoreResultType
) -> None:
    """Register the configured OIDC providers and their views."""
    providers: list[OidcAuthProvider] = []
    for provider_id, provider_conf in conf.items():
        group_ids = list(provider_conf[CONF_GROUP_MAPPING].values())
        if (default_group := provider_conf.get(CONF_DEFAULT_GROUP)) is not None:
            group_ids.append(default_group)
        if missing := [
            group_id
            for group_id in group_ids
            if await hass.auth.async_get_group(group_id) is None
        ]:
            _LOGGER.error(
                "OIDC provider %s is not set up: unknown groups %s",
                provider_id,
                ", ".join(missing),
            )
            continue
        provider = hass.auth.async_add_auth_provider(
            OidcAuthProvider,
            {
                **provider_conf,
                CONF_TYPE: PROVIDER_TYPE,
                CONF_ID: provider_id,
                CONF_NAME: provider_conf.get(CONF_NAME, provider_id),
            },
        )
        if TYPE_CHECKING:
            assert isinstance(provider, OidcAuthProvider)
        providers.append(provider)

    if providers:
        hass.data[DATA_OIDC_PROVIDERS] = providers
        hass.http.register_view(OidcRedirectView())
        hass.http.register_view(OidcCallbackView(store_result))


class OidcAuthProvider(AuthProvider):
    """Auth provider that signs people in at an OpenID Connect identity provider."""

    DEFAULT_TITLE = "OpenID Connect"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the provider."""
        super().__init__(*args, **kwargs)
        self.flows: dict[str, OidcLoginFlow] = {}
        self._pending_meta: dict[str, tuple[datetime, UserMeta]] = {}
        self._metadata: OidcMetadata | None = None
        self._keys: OidcKeys | None = None
        self._metadata_lock = asyncio.Lock()

    async def async_get_metadata(self) -> tuple[OidcMetadata, OidcKeys]:
        """Return the provider metadata and keys, loading them on first use."""
        async with self._metadata_lock:
            if self._metadata is None or self._keys is None:
                session = async_get_clientsession(self.hass)
                if (metadata_url := self.config.get(CONF_METADATA_URL)) is not None:
                    metadata = await oidc_client.async_discover(session, metadata_url)
                else:
                    metadata = OidcMetadata(
                        issuer=self.config[CONF_ISSUER],
                        authorization_endpoint=self.config[CONF_AUTHORIZATION_ENDPOINT],
                        token_endpoint=self.config[CONF_TOKEN_ENDPOINT],
                        jwks_uri=self.config[CONF_JWKS_URI],
                        userinfo_endpoint=self.config.get(CONF_USERINFO_ENDPOINT),
                    )
                self._metadata = metadata
                self._keys = OidcKeys(session, metadata.jwks_uri)
            return self._metadata, self._keys

    @override
    async def async_login_flow(self, context: AuthFlowContext | None) -> OidcLoginFlow:
        """Return a flow to sign in at the identity provider."""
        return OidcLoginFlow(self)

    async def async_find_credentials(self, iss: str, sub: str) -> Credentials | None:
        """Return the stored credentials of an identity."""
        data = {"iss": iss, "sub": sub}
        return next(
            (creds for creds in await self.async_credentials() if creds.data == data),
            None,
        )

    @callback
    def async_set_new_user_meta(self, credentials: Credentials, meta: UserMeta) -> None:
        """Remember the user meta for new credentials until their code is redeemed."""
        now = dt_util.utcnow()
        self._pending_meta = {
            credentials_id: pending
            for credentials_id, pending in self._pending_meta.items()
            if now - pending[0] < PENDING_META_LIFETIME
        }
        self._pending_meta[credentials.id] = (now, meta)

    @override
    async def async_user_meta_for_credentials(
        self, credentials: Credentials
    ) -> UserMeta:
        """Return the user meta the login flow determined."""
        # Without it the new user would get the admin group.
        if (pending := self._pending_meta.pop(credentials.id, None)) is None:
            raise InvalidAuthError("Sign in again")
        return pending[1]

    @override
    @callback
    def async_validate_refresh_token(
        self, refresh_token: RefreshToken, remote_ip: str | None = None
    ) -> None:
        """Refuse sessions older than the maximum session age."""
        if (
            dt_util.utcnow() - refresh_token.created_at
            > self.config[CONF_MAX_SESSION_AGE]
        ):
            raise InvalidAuthError("Session expired, sign in again")


@dataclass(slots=True)
class ReturnTo:
    """Where the finished login goes, as the redirect view learned it."""

    client_id: str
    state: str | None
    store_token: bool
    callback_url: str


class OidcLoginFlow(LoginFlow[OidcAuthProvider]):
    """Login flow that sends the browser to the identity provider."""

    def __init__(self, auth_provider: OidcAuthProvider) -> None:
        """Initialize the login flow."""
        super().__init__(auth_provider)
        self._created_at = dt_util.utcnow()
        self._state = secrets.token_urlsafe(32)
        self._nonce = secrets.token_urlsafe(32)
        self._verifier, self._challenge = oidc_client.generate_pkce()
        self.return_to: ReturnTo | None = None
        self.callback_received = False
        self._credentials: Credentials | None = None
        self._refusal: str | None = None
        self._name = ""
        self._group = ""

    @property
    def _conf(self) -> dict[str, Any]:
        return self._auth_provider.config

    @override
    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> AuthFlowResult:
        """Send the user to the redirect view."""
        try:
            await self._auth_provider.async_get_metadata()
        except OidcError as err:
            _LOGGER.warning("OIDC provider %s unavailable: %s", self._provider_id, err)
            return self.async_abort(reason="idp_unavailable")
        self._auth_provider.flows[self.flow_id] = self
        return self.async_external_step(
            step_id="authorize", url=f"{REDIRECT_PATH}?flow_id={self.flow_id}"
        )

    async def async_authorize_url(self, return_to: ReturnTo) -> str:
        """Remember where the login returns to and return the provider's URL."""
        self.return_to = return_to
        metadata, _ = await self._auth_provider.async_get_metadata()
        return oidc_client.build_authorize_url(
            metadata,
            self._conf[CONF_CLIENT_ID],
            return_to.callback_url,
            self._conf[CONF_SCOPE],
            self._state,
            self._nonce,
            self._challenge,
        )

    async def async_step_authorize(
        self, user_input: dict[str, str] | None = None
    ) -> AuthFlowResult:
        """Process the provider's answer from the callback view."""
        # An external step may only be followed by external_done, so a refusal
        # is carried to the finish step.
        self._refusal = await self._async_process_answer(user_input)
        return self.async_external_step_done(next_step_id="finish")

    async def _async_process_answer(
        self, user_input: dict[str, str] | None
    ) -> str | None:
        """Check the provider's answer; return the reason to refuse it, if any."""
        if user_input is None or self.return_to is None:
            return self._refuse("invalid_state", "callback without redirect")
        if dt_util.utcnow() - self._created_at > FLOW_LIFETIME:
            return self._refuse("login_expired", "flow too old")
        if not secrets.compare_digest(
            user_input.get("state", "").encode(), self._state.encode()
        ):
            return self._refuse("invalid_state", "state does not match")

        metadata, keys = await self._auth_provider.async_get_metadata()
        iss = user_input.get("iss")
        if (iss is None and metadata.iss_parameter_supported) or (
            iss is not None and iss != metadata.issuer
        ):
            return self._refuse("invalid_state", "iss parameter does not match")
        if "error" in user_input:
            return self._refuse("idp_error", f"provider error {user_input['error']}")
        if not (code := user_input.get("code")):
            return self._refuse("idp_error", "no code")

        session = async_get_clientsession(self.hass)
        try:
            tokens = await oidc_client.async_exchange_code(
                session,
                metadata,
                self._conf[CONF_CLIENT_ID],
                self._conf.get(CONF_CLIENT_SECRET),
                code,
                self.return_to.callback_url,
                self._verifier,
            )
        except OidcError as err:
            return self._refuse("idp_error", str(err))
        try:
            claims = await oidc_client.async_verify_id_token(
                keys,
                metadata,
                self._conf[CONF_CLIENT_ID],
                tokens["id_token"],
                self._nonce,
            )
            claims = await self._async_add_userinfo(metadata, claims, tokens)
        except OidcError as err:
            return self._refuse("invalid_token", str(err))

        names = self._conf[CONF_CLAIMS]
        groups = _groups(claims.get(names[CONF_CLAIM_GROUPS]))
        group = next(
            (
                ha_group
                for idp_group, ha_group in self._conf[CONF_GROUP_MAPPING].items()
                if idp_group in groups
            ),
            self._conf.get(CONF_DEFAULT_GROUP),
        )
        if group is None:
            return self._refuse("not_allowed", f"no mapped group for {claims['sub']}")

        credentials = await self._auth_provider.async_find_credentials(
            metadata.issuer, claims["sub"]
        )
        if credentials is None:
            if not self._conf[CONF_AUTOPROVISION]:
                return self._refuse("not_linked", f"unknown subject {claims['sub']}")
            credentials = self._auth_provider.async_create_credentials(
                {"iss": metadata.issuer, "sub": claims["sub"]}
            )

        name = claims.get(names[CONF_CLAIM_NAME]) or claims.get(
            names[CONF_CLAIM_USERNAME]
        )
        self._name = name if isinstance(name, str) else claims["sub"]
        self._group = group
        self._credentials = credentials
        return None

    async def async_step_finish(
        self, user_input: dict[str, str] | None = None
    ) -> AuthFlowResult:
        """Prepare or update the user and finish the login."""
        if self._refusal is not None:
            return self.async_abort(reason=self._refusal)
        credentials = self._credentials
        if TYPE_CHECKING:
            assert credentials is not None
        if credentials.is_new:
            self._auth_provider.async_set_new_user_meta(
                credentials,
                UserMeta(
                    name=self._name,
                    is_active=True,
                    group=self._group,
                    local_only=self._conf[CONF_LOCAL_ONLY],
                ),
            )
        elif (
            user := await self._auth_manager.async_get_user_by_credentials(credentials)
        ) is not None:
            # HA expects its owner to stay an administrator.
            group_ids = None if user.is_owner else [self._group]
            if user.name != self._name or (
                group_ids is not None
                and [group.id for group in user.groups] != group_ids
            ):
                await self._auth_manager.async_update_user(
                    user, name=self._name, group_ids=group_ids
                )
        return await self.async_finish(credentials)

    @override
    @callback
    def async_remove(self) -> None:
        """Forget the flow when it ends."""
        self._auth_provider.flows.pop(self.flow_id, None)

    @property
    def _provider_id(self) -> str | None:
        return self._auth_provider.id

    def _refuse(self, reason: str, detail: str) -> str:
        _LOGGER.warning(
            "OIDC login with %s refused (%s): %s", self._provider_id, reason, detail
        )
        return reason

    async def _async_add_userinfo(
        self, metadata: OidcMetadata, claims: dict[str, Any], tokens: dict[str, Any]
    ) -> dict[str, Any]:
        """Fill configured claims the id_token lacks from the userinfo endpoint."""
        if (
            all(name in claims for name in self._conf[CONF_CLAIMS].values())
            or metadata.userinfo_endpoint is None
            or not isinstance(access_token := tokens.get("access_token"), str)
        ):
            return claims
        userinfo = await oidc_client.async_fetch_userinfo(
            async_get_clientsession(self.hass), metadata, access_token
        )
        if userinfo.get("sub") != claims["sub"]:
            raise OidcError("userinfo subject does not match the id_token")
        return {**userinfo, **claims}


def _groups(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {group for group in value if isinstance(group, str)}
    return set()


def _find_flow(hass: HomeAssistant, flow_id: str) -> OidcLoginFlow | None:
    return next(
        (
            provider.flows[flow_id]
            for provider in hass.data.get(DATA_OIDC_PROVIDERS, ())
            if flow_id in provider.flows
        ),
        None,
    )


def _error_page(message: str, status: HTTPStatus) -> web.Response:
    response = web.Response(
        status=status,
        content_type="text/html",
        text=(
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width'>"
            "<title>Sign-in failed</title></head><body><h1>Sign-in failed</h1>"
            f"<p>{escape(message)}</p>"
            "<p><a href='/'>Back to Home Assistant</a></p></body></html>"
        ),
    )
    response.del_cookie(COOKIE_NAME, path="/auth/oidc")
    return response


class OidcRedirectView(HomeAssistantView):
    """Bind the browser to the flow and send it to the identity provider."""

    url = REDIRECT_PATH
    name = "auth:oidc:redirect"
    requires_auth = False

    async def get(self, request: web.Request) -> web.Response:
        """Redirect to the identity provider."""
        hass = request.app[KEY_HASS]
        query = request.query
        if (flow := _find_flow(hass, query.get("flow_id", ""))) is None:
            return self.json_message("Invalid flow specified", HTTPStatus.NOT_FOUND)
        client_id = query.get("client_id", "")
        if (
            flow.return_to is not None
            or flow.context["ip_address"] != ip_address(request.remote)  # type: ignore[arg-type]
            or not indieauth.verify_client_id(
                client_id, request_scheme=request.scheme, request_netloc=request.host
            )
        ):
            return self.json_message("Invalid request", HTTPStatus.BAD_REQUEST)

        url = await flow.async_authorize_url(
            ReturnTo(
                client_id=client_id,
                state=query.get("state"),
                store_token=query.get("storeToken") == "true",
                callback_url=f"{request.scheme}://{request.host}{CALLBACK_PATH}",
            )
        )
        response = web.Response(status=HTTPStatus.FOUND, headers={"Location": url})
        response.set_cookie(
            COOKIE_NAME,
            flow.flow_id,
            max_age=int(FLOW_LIFETIME.total_seconds()),
            path="/auth/oidc",
            httponly=True,
            samesite="Lax",
            secure=request.scheme == "https",
        )
        return response


class OidcCallbackView(HomeAssistantView):
    """Finish the login with the identity provider's answer."""

    url = CALLBACK_PATH
    name = "auth:oidc:callback"
    requires_auth = False

    def __init__(self, store_result: StoreResultType) -> None:
        """Initialize the view."""
        self._store_result = store_result

    async def get(self, request: web.Request) -> web.Response:
        """Handle the identity provider's redirect."""
        hass = request.app[KEY_HASS]
        flow = _find_flow(hass, request.cookies.get(COOKIE_NAME, ""))
        if flow is None or flow.return_to is None or flow.callback_received:
            return _error_page(
                "This sign-in is no longer valid. Please try again.",
                HTTPStatus.BAD_REQUEST,
            )
        flow.callback_received = True
        return_to = flow.return_to

        flow_mgr = hass.auth.login_flow
        user_input = {
            key: request.query[key]
            for key in ("code", "state", "iss", "error")
            if key in request.query
        }
        result = await flow_mgr.async_configure(flow.flow_id, user_input)
        if result["type"] is data_entry_flow.FlowResultType.EXTERNAL_STEP_DONE:
            result = await flow_mgr.async_configure(flow.flow_id)
        if result["type"] is not data_entry_flow.FlowResultType.CREATE_ENTRY:
            reason = result.get("reason", "")
            if reason in WRONG_LOGIN_REASONS:
                await process_wrong_login(request)
            return _error_page(
                ERROR_MESSAGES.get(reason, "The sign-in failed."),
                HTTPStatus.FORBIDDEN,
            )

        redirect_uri = result["context"]["redirect_uri"]
        try:
            result = await login_flow.async_finish_login(
                hass, request, return_to.client_id, result, self._store_result
            )
        except login_flow.LoginBlocked as err:
            return _error_page(err.message, err.status)

        query = {"code": cast(str, result["result"])}
        if return_to.state is not None:
            query["state"] = return_to.state
        if return_to.store_token:
            query["storeToken"] = "true"
        response = web.Response(
            status=HTTPStatus.FOUND,
            headers={"Location": str(URL(redirect_uri).update_query(query))},
        )
        response.del_cookie(COOKIE_NAME, path="/auth/oidc")
        return response
