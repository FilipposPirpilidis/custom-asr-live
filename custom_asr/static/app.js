const $=id=>document.getElementById(id);
let current=null, serverReady=false, historyCount=0, modelKey='';
const models={
  'cohere-greek': {name:'Cohere Greek Enhanced MLX 6-bit', hint:'Automatic, Greek, or English recognition. Partials can change.'},
  'cohere': {name:'Cohere Original MLX 6-bit', hint:'Automatic, Greek, or English recognition. Partials can change.'},
  'parakeet-ultra': {name:'Parakeet Ultra FP16', hint:'Automatic multilingual recognition, including Greek and English.'},
  'sophea-canary': {name:'Sophea-Canary BF16', hint:'Greek or English, configured on the server.'},
  'nemotron-unified': {name:'Nemotron Labs Unified', hint:'Automatic, Greek, or English recognition.'}
};
const options=['mode','language','token'];
function status(text,kind=''){ $('status').textContent=text;$('dot').className=kind; }
function controls(){const active=!!current;options.forEach(id=>$(id).disabled=active);$('start').disabled=active||!serverReady;$('finish').disabled=!current?.recording||current.finishing;$('cancel').disabled=!active;}
function error(text){$('error').textContent=text;$('error').hidden=false;}
async function check(){try{const response=await fetch('/health');if(!response.ok)throw Error('Server unavailable');const data=await response.json();modelKey=data.available_models[0];
const model=models[modelKey];
$('language-option').hidden=!data.language_prompts?.includes('el');
if($('language-option').hidden)$('language').value='auto';
$('model-title').textContent=model?.name??'Custom ASR Live';
$('hint').textContent=model?.hint??'Transcription with the server’s loaded model.';
serverReady=data.ready&&!data.busy&&(!data.browser_auth_required||!!$('token').value.trim());if(!current)status(data.browser_auth_required&&!$('token').value.trim()?'Paste your API token to start.':data.busy?'Server is busy with another test.':data.ready?'Model ready on this Mac':'Model is loading…',serverReady?'ready':'');}catch(e){serverReady=false;if(!current)status('Server unavailable. Check that it is running.');}controls();}
function render(s){$('transcript').replaceChildren();for(const entry of [...s.segments.entries()].sort((a,b)=>a[0]-b[0])){const span=document.createElement('span');span.textContent=entry[1].text+' ';span.className=entry[1].final?'':'partial';$('transcript').append(span);}$('placeholder').hidden=s.segments.size>0;}
async function stopAudio(s){s.recording=false;s.stream?.getTracks().forEach(t=>t.stop());s.source?.disconnect();s.node?.disconnect();if(s.ctx&&s.ctx.state!=='closed')await s.ctx.close().catch(()=>{});$('level').style.width='0%';}
async function cleanup(s){if(s.cleaned)return;s.cleaned=true;clearTimeout(s.timeout);s.resolveFlush?.();await stopAudio(s);if(s.ws&&s.ws.readyState<2)s.ws.close();if(current===s){current=null;controls();check();}}
function save(s){if(s.saved)return;s.saved=true;const text=[...s.segments.entries()].sort((a,b)=>a[0]-b[0]).map(([,v])=>v.text).filter(Boolean).join(' ');if(!historyCount++)$('history').replaceChildren();const card=document.createElement('article');card.className='test';const label=document.createElement('small');label.textContent=s.label+' · '+new Date().toLocaleTimeString();const p=document.createElement('p');p.textContent=text||'No speech recognized.';card.append(label,p);$('history').prepend(card);while($('history').children.length>10)$('history').lastElementChild.remove();}
function fail(s,message){if(current!==s||s.cleaned)return;error(message);$('badge').textContent='Test interrupted';cleanup(s);}
$('start').onclick=async()=>{
  if(current)return;$('error').hidden=true;
  const s={segments:new Map(),recording:false,finishing:false,label:models[modelKey]?.name??modelKey,cleaned:false};current=s;controls();status('Requesting microphone…');$('badge').textContent=s.label;render(s);['latency','backlog','duration'].forEach(id=>$(id).textContent='—');
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw Error('Microphone access requires localhost or HTTPS.');
    s.ctx=new AudioContext();await s.ctx.resume();
    s.stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
    if(s.cleaned){s.stream.getTracks().forEach(t=>t.stop());return;}
    s.stream.getAudioTracks()[0].onended=()=>{if(current===s&&s.recording)fail(s,'Microphone disconnected. Please start a new test.');};
    await s.ctx.audioWorklet.addModule('/static/pcm-worklet.js');if(s.cleaned)return;
    s.node=new AudioWorkletNode(s.ctx,'pcm-capture');s.source=s.ctx.createMediaStreamSource(s.stream);
    s.node.port.onmessage=({data})=>{
      if(s.cleaned)return;
      if(data.type==='audio'&&s.ws?.readyState===WebSocket.OPEN&&s.recording){if(s.ws.bufferedAmount>96000){fail(s,'Connection is falling behind. Test stopped to avoid losing words.');return;}s.ws.send(data.buffer);}
      if(data.type==='level')$('level').style.width=Math.min(100,data.value*500)+'%';
      if(data.type==='flushed')s.resolveFlush?.();
    };
    const token=$('token').value.trim();
    const protocols=token?['homebuddy-asr','hb-token.'+btoa(token).replaceAll('+','-').replaceAll('/','_').replaceAll('=','')]:[];
    s.ws=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/v1/asr/stream`,protocols);
    s.timeout=setTimeout(()=>fail(s,'Timed out connecting to the model.'),12000);
    s.ws.onopen=()=>{const start={type:'start',sample_rate:16000,channels:1,mode:$('mode').value};if(!$('language-option').hidden)start.language=$('language').value;s.ws.send(JSON.stringify(start));};
    s.ws.onmessage=({data})=>{if(s.cleaned)return;try{const msg=JSON.parse(data);
      if(msg.type==='loading'){clearTimeout(s.timeout);status('Loading '+msg.model+' model…');s.timeout=setTimeout(()=>fail(s,'Model loading timed out.'),180000);}
      else if(msg.type==='ready'){clearTimeout(s.timeout);s.recording=true;s.source.connect(s.node);s.node.connect(s.ctx.destination);status('Listening…','live');controls();}
      else if(msg.type==='partial'||msg.type==='final'){s.segments.set(msg.segment_id,{text:msg.text,final:msg.type==='final'});render(s);$('latency').textContent=msg.inference_ms+' ms';$('backlog').textContent=msg.backlog_ms+' ms';$('duration').textContent=(msg.audio_received_ms/1000).toFixed(1)+' s';}
      else if(msg.type==='endpoint')status('Phrase finished — still listening','live');
      else if(msg.type==='done'){save(s);$('badge').textContent='Finished';cleanup(s);}
      else if(msg.type==='cancelled'){$('badge').textContent='Cancelled';cleanup(s);}
      else if(msg.type==='error')fail(s,msg.message||`Server: ${msg.code}`);
    }catch(e){fail(s,'Unexpected server response.');}};
    s.ws.onerror=()=>fail(s,'WebSocket connection failed. Check the server and its authentication settings.');
    s.ws.onclose=()=>{if(!s.cleaned)fail(s,'Connection closed before the test finished.');};
  }catch(e){fail(s,e.name==='NotAllowedError'?'Microphone permission denied. Allow microphone access for this page and try again.':e.message);}
};
$('finish').onclick=async()=>{const s=current;if(!s?.recording||s.finishing)return;s.finishing=true;controls();status('Finishing transcription…');try{
  await new Promise(resolve=>{s.resolveFlush=resolve;s.node.port.postMessage('finish');s.timeout=setTimeout(()=>{fail(s,'Microphone did not finish cleanly. Please retry.');resolve();},3000);});
  if(s.cleaned)return;clearTimeout(s.timeout);await stopAudio(s);if(s.cleaned)return;s.ws.send(JSON.stringify({type:'finish'}));s.timeout=setTimeout(()=>fail(s,'Final transcription timed out.'),30000);
}catch(e){fail(s,e.message);}};
$('cancel').onclick=()=>{const s=current;if(!s)return;if(s.ws?.readyState===WebSocket.OPEN)s.ws.send(JSON.stringify({type:'cancel'}));$('badge').textContent='Cancelled';cleanup(s);};
$('clear').onclick=()=>{$('history').replaceChildren();historyCount=0;};
window.addEventListener('pagehide',()=>{if(current){current.stream?.getTracks().forEach(t=>t.stop());current.ws?.close();current.ctx?.close();}});
check();setInterval(()=>{if(!current)check();},5000);

$('token').oninput=()=>check();
