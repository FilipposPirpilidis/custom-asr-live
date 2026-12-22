# Custom ASR API v1

The Mac microphone page is at `http://127.0.0.1:8768/`. The Docker gateway uses port 8769 on the configured bind address. Use HTTPS/WSS for remote access.
This is a HomeBuddy custom protocol with Soniox-like streaming behavior, not a drop-in Soniox endpoint. It has no invented word confidences, translation, diarization, or word timestamps.

## Authentication

REST and native WebSocket clients: `Authorization: Bearer <token>`.
Missing/wrong REST credentials return HTTP 401; rejected WebSocket handshakes return HTTP 403 (policy close before acceptance). The health endpoint and static microphone page are public; inference and model discovery require the token. Query-string tokens are not accepted.

Browser WebSocket clients cannot set custom headers. Send protocols `homebuddy-asr` and `hb-token.<base64url-token-without-padding>`. The server selects only `homebuddy-asr`, never echoes the token. The bundled page handles this. Tokens must contain at least 16 ASCII characters; the generated one is 256-bit URL-safe random data.

## GET /health

Public status: `ready`, `busy`, `model`, `available_models`, `available_decoders`, `target_languages`, `browser_auth_required`, `cohere_fast_manual` (fast manual mode available). Gateway returns 503 when the worker cannot be reached. No token is returned.

## GET /v1/models

Authenticated discovery. Returns the loaded model first, followed by any legacy aliases for the same checkpoint. Each entry includes its language prompts, input format, sample rate, frame size, and decoder. The response also includes the API version and `max_concurrent_sessions: 1`.

## WebSocket /v1/asr/stream

1. Authenticate the handshake.
2. Within 10 seconds send:

```json
{"type":"start","audio_format":"pcm_s16le","sample_rate":16000,"channels":1,"mode":"manual","silence_ms":800}
```

Omit `model` and `language` to use the worker settings. Both Cohere models (`cohere-greek` by default, `cohere` for Original), Parakeet Ultra and Sophea accept `nemotron-unified` as a compatibility alias for older HomeBuddy clients. Cohere and Nemotron accept `auto`, `el` or `en` as the language hint. Parakeet uses automatic multilingual recognition. Sophea uses the server’s `ASR_SOPHEA_LANGUAGE`. Omitted mode defaults to `auto`; use `manual` for hold-to-speak. `silence_ms` must be an integer 300–3000. The `ready` event identifies the actual checkpoint.

```json
{"type":"ready","model":"Petrouil/cohere-transcribe-2.0-nano-greek","cohere_fast":true,"frame_bytes":640,"mode":"manual","decoding":"buffered-streaming"}
```

3. Send binary frames of **exactly 640 bytes**: 320 signed little-endian 16-bit samples, 16kHz, mono, 20ms. No WAV header, base64, LC3 or Opus. Decode/resample glasses audio before sending. Keep sending captured silence if waiting in a session; 30 seconds without any message times out. Pad the last incomplete PCM frame with zeros.
4. Handle events:

```json
{"type":"partial","segment_id":0,"revision":1,"text":"Hello κόσμε","reason":"partial","audio_received_ms":1500,"inference_ms":100,"backlog_ms":80}
```

A partial is the **complete current segment**, not a text delta. Replace that segment's provisional text. `final` has the same fields: commit it once, clearing its provisional text. Finals may have empty text for silence. Track `(connection, segment_id, revision)`; IDs restart for each connection. Never append each partial or concatenate a final with its previous partial.

`ready.cohere_fast` is true only for fast manual Cohere sessions (default for both variants; disable with `ASR_COHERE_FAST=0`). The initial partial threshold is 500 ms; subsequent thresholds are twice the larger of decode time and queued audio, bounded to 500–1500 ms. These are audio thresholds, not delivery guarantees. Finish can reuse a nonempty partial only for identical audio, segment and language.

`reason` is `partial`, `silence`, `speech_pause`, `segment_limit`, or `finish`.
- `speech_pause`: fast manual mode tries to commit at 360 ms of silence if the buffered segment is at least four seconds long. Empty results keep the audio for later decoding. A pause final does not end the turn or send `endpoint`. Keep streaming and accumulate all finals through `done`.
- `endpoint`: auto-mode silence boundary after a final; the socket stays open for further speech.
- A `segment_limit` final commits part of an ongoing utterance. Cohere, Nemotron and Parakeet use a 20-second cap. Sophea prefers a short pause after eight seconds and caps the segment at twelve seconds. The session stays open.
- `done`: Finish completed. No more transcripts; socket closes normally.
- `cancelled`: Cancel completed; discard the uncommitted segment.
- `error`: contains `code` and optionally `message`; socket then closes. Codes include `busy`, `not_ready`, `ValueError`, timeout/queue errors, `inference_failed`, and gateway `worker_unavailable`. Do not automatically replay an entire utterance after an ambiguous disconnect; that can duplicate downstream requests.

Finish by sending `{"type":"finish"}` once after the last audio frame. It flushes remaining audio, emits one final then `done`. Cancel with `{"type":"cancel"}`; no final is sent. A new session needs a new WebSocket. The model remains loaded.

The client must accumulate committed segments for an utterance and submit its AI request exactly once, on its chosen endpoint or `done`, not on every `final`. The server does not call an AI backend or execute commands.

## Swift connection example

```swift
var request = URLRequest(url: URL(string: "wss://YOUR-ASR-HOST/v1/asr/stream")!)
request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
let socket = URLSession.shared.webSocketTask(with: request)
socket.resume()
let start = #"{"type":"start","mode":"manual","sample_rate":16000,"channels":1}"#
try await socket.send(.string(start))
// Run a receive loop and wait for ready before sending PCM frames.
// try await socket.send(.data(pcmFrame)) // exactly 640 bytes
// After release and last audio frame:
// try await socket.send(.string(#"{"type":"finish"}"#))
```

Keep receiving until `done`, `cancelled`, or an error. Store the token in Keychain. Existing Soniox/Apple/local ASR providers should not be repointed to this protocol without a dedicated custom-provider adapter.
