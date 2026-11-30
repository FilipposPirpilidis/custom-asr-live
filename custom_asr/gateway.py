"""Container-friendly authenticated gateway; model inference stays on macOS."""
import asyncio
import contextlib
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
import httpx
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from .auth import configured_token, validate_configuration, http_authorized, websocket_authorized


def create_gateway():
    worker = os.getenv('ASR_WORKER_URL', 'http://host.docker.internal:8768').rstrip('/')
    parts = urlsplit(worker)
    if parts.scheme not in ('http', 'https') or not parts.hostname or parts.query or parts.fragment or parts.path or parts.username:
        raise ValueError('ASR_WORKER_URL must be an HTTP(S) origin')
    ws_worker = ('wss' if parts.scheme == 'https' else 'ws') + '://' + parts.netloc

    @asynccontextmanager
    async def lifespan(app):
        validate_configuration()
        if not configured_token():
            raise RuntimeError('The gateway requires a token')
        yield

    app = FastAPI(lifespan=lifespan, title='HomeBuddy Custom ASR Gateway', version='1.0')
    static = Path(__file__).parent/'static'
    app.mount('/static', StaticFiles(directory=static), name='static')

    @app.get('/')
    async def page(): return FileResponse(static/'index.html')

    async def forward(path):
        try:
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                response = await client.get(worker+path, headers={'Authorization': 'Bearer '+configured_token()})
                return JSONResponse(response.json(), status_code=response.status_code)
        except (httpx.HTTPError, ValueError):
            return JSONResponse({'ready': False, 'error': 'worker_unavailable'}, status_code=503)

    @app.get('/health')
    async def health(): return await forward('/health')

    @app.get('/v1/models')
    async def models(request: Request):
        http_authorized(request)
        return await forward('/v1/models')

    @app.websocket('/v1/asr/stream')
    async def stream(ws: WebSocket):
        authorized, protocol = websocket_authorized(ws)
        if not authorized:
            await ws.close(code=1008, reason='Bearer token required')
            return
        await ws.accept(subprotocol=protocol)
        try:
            async with websockets.connect(ws_worker+'/v1/asr/stream',
                    additional_headers={'Authorization': 'Bearer '+configured_token()},
                    max_size=65536, max_queue=8, open_timeout=10, close_timeout=3) as upstream:
                async def to_worker():
                    while True:
                        message = await ws.receive()
                        if message['type'] == 'websocket.disconnect':
                            return
                        if message.get('bytes') is not None:
                            await upstream.send(message['bytes'])
                        elif message.get('text') is not None:
                            await upstream.send(message['text'])
                async def to_client():
                    async for message in upstream:
                        if isinstance(message, bytes): await ws.send_bytes(message)
                        else: await ws.send_text(message)
                tasks = [asyncio.create_task(to_worker()), asyncio.create_task(to_client())]
                try:
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for task in done: task.result()
                finally:
                    for task in tasks: task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except (WebSocketDisconnect, websockets.ConnectionClosed):
            pass
        except Exception:
            with contextlib.suppress(Exception):
                await ws.send_json({'type': 'error', 'code': 'worker_unavailable', 'message': 'ASR worker unavailable; retry shortly'})
        finally:
            with contextlib.suppress(Exception): await ws.close()
    return app

app = create_gateway()
