import asyncio, json, base64
from pathlib import Path
import httpx,websockets
secret=Path('.secrets/asr-token').read_text().strip()
base='http://127.0.0.1:8769'
with httpx.Client() as c:
 r=c.get(base+'/health'); print('Health:',r.status_code,r.json())
 assert r.status_code==200 and r.json()['ready']
 assert c.get(base+'/v1/models').status_code==401
 assert c.get(base+'/v1/models',headers={'Authorization':'Bearer invalid'}).status_code==401
 r=c.get(base+'/v1/models',headers={'Authorization':'Bearer '+secret});print('Models:',r.status_code);assert r.status_code==200
async def main():
 url='ws://127.0.0.1:8769/v1/asr/stream'
 try:
  async with websockets.connect(url): raise AssertionError('unauthenticated access')
 except websockets.exceptions.InvalidStatus as e:
  assert e.response.status_code==403
 for browser in (False,True):
  opts=({'subprotocols':['homebuddy-asr','hb-token.'+base64.urlsafe_b64encode(secret.encode()).decode().rstrip('=')]} if browser else {'additional_headers':{'Authorization':'Bearer '+secret}})
  async with websockets.connect(url,**opts) as ws:
   await ws.send(json.dumps({'type':'start','mode':'manual','language':'el'}))
   assert json.loads(await ws.recv())['type']=='ready'
   await ws.send(bytes(640));await ws.send(json.dumps({'type':'finish'}))
   assert json.loads(await ws.recv())['type']=='final'
   assert json.loads(await ws.recv())['type']=='done'
  await asyncio.sleep(.1)
  print('Authenticated WebSocket passed:', 'browser' if browser else 'Bearer')
asyncio.run(main())
