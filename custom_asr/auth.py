"""Shared authentication; tokens never belong in URLs or logs."""
import base64
import binascii
import hmac
import os
from pathlib import Path
from fastapi import HTTPException


def configured_token():
    path = os.getenv('ASR_TOKEN_FILE')
    try:
        token = Path(path).read_text().strip() if path else os.getenv('ASR_TOKEN', '')
    except FileNotFoundError as error:
        raise RuntimeError('Token file missing. Run scripts/create-token.py or set ASR_TOKEN_FILE.') from error
    if token and (len(token) < 16 or not token.isascii()):
        raise ValueError('ASR token must be at least 16 ASCII characters')
    return token


def validate_configuration():
    if not configured_token() and os.getenv('ASR_ALLOW_INSECURE_LOCAL') != '1':
        raise RuntimeError('Set ASR_TOKEN_FILE or ASR_TOKEN before starting the server')


def matches(provided, expected):
    return bool(expected and provided.isascii() and hmac.compare_digest(provided, expected))


def http_authorized(request):
    token = configured_token()
    if matches(request.headers.get('authorization', ''), 'Bearer ' + token) and token:
        return
    if not token and os.getenv('ASR_ALLOW_INSECURE_LOCAL') == '1' and request.client and request.client.host in ('127.0.0.1', '::1', 'testclient'):
        return
    raise HTTPException(401, 'Bearer token required', headers={'WWW-Authenticate': 'Bearer'})


def websocket_authorized(ws):
    token = configured_token()
    if token and matches(ws.headers.get('authorization', ''), 'Bearer ' + token):
        return True, None
    protocols = ws.scope.get('subprotocols', [])
    # Browsers cannot set Authorization. Token travels in the handshake, not URL.
    if token and 'homebuddy-asr' in protocols:
        candidates = [p[9:] for p in protocols if p.startswith('hb-token.')]
        if len(candidates) == 1:
            try:
                raw = base64.b64decode(candidates[0] + '=' * (-len(candidates[0]) % 4), altchars=b'-_', validate=True).decode('ascii')
                if matches(raw, token):
                    return True, 'homebuddy-asr'
            except (ValueError, UnicodeError, binascii.Error):
                pass
    local = ws.client and ws.client.host in ('127.0.0.1', '::1', 'testclient')
    return bool(not token and os.getenv('ASR_ALLOW_INSECURE_LOCAL') == '1' and local), None
