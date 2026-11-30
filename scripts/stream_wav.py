"""Replay 16kHz mono PCM16 WAV at real-time speed, printing live events."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import wave
import websockets

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('wav')
    parser.add_argument('--url', default='ws://127.0.0.1:8769/v1/asr/stream')
    parser.add_argument('--mode', choices=['auto', 'manual'], default='auto')
    parser.add_argument('--language', choices=['auto','el','en'], default='auto')
    args = parser.parse_args()
    token_path = Path(os.getenv('ASR_TOKEN_FILE', Path(__file__).resolve().parents[1]/'.secrets/asr-token'))
    token = os.getenv('ASR_TOKEN') or (token_path.read_text().strip() if token_path.exists() else '')
    headers = {'Authorization': 'Bearer ' + token} if token else {}
    with wave.open(args.wav, 'rb') as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError('Input must be 16kHz mono PCM16 WAV')
        async with websockets.connect(args.url, additional_headers=headers) as ws:
            await ws.send(json.dumps(dict(type='start', language=args.language, mode=args.mode, sample_rate=16000, channels=1)))
            while True:
                response = await ws.recv()
                print(response, flush=True)
                event = json.loads(response)
                if event['type'] == 'ready': break
                if event['type'] == 'error': raise RuntimeError(response)
            async def receive():
                async for message in ws:
                    print(message, flush=True)
                    if json.loads(message)['type'] in ('done', 'cancelled', 'error'):
                        return
            receiving = asyncio.create_task(receive())
            while chunk := audio.readframes(320):
                if receiving.done():
                    await receiving
                    return
                await ws.send(chunk.ljust(640, b'\0'))
                await asyncio.sleep(0.02)
            await ws.send(json.dumps(dict(type='finish')))
            await receiving

asyncio.run(main())
