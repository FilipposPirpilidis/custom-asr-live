const fs=require('fs'),vm=require('vm'),assert=require('assert');
for(const rate of [16000,44100,48000]){
 let Processor;const messages=[];
 const context={sampleRate:rate,AudioWorkletProcessor:class{constructor(){this.port={postMessage:m=>messages.push(m)}}},registerProcessor:(_,c)=>Processor=c};
 vm.runInNewContext(fs.readFileSync(process.argv[2],'utf8'),context);
 const p=new Processor();
 let remain=rate;
 while(remain){const count=Math.min(128,remain);p.process([[new Float32Array(count).fill(.25)]]);remain-=count;}
 p.port.onmessage({data:'finish'});
 const audio=messages.filter(m=>m.type==='audio');
 assert.equal(audio.length,50,`${rate}: exactly one second of PCM`);
 for(const m of audio){assert.equal(m.buffer.byteLength,640);assert.equal(new DataView(m.buffer).getInt16(0,true),8192);}
 assert.equal(messages.at(-1).type,'flushed');assert.equal(p.process([]),false);
 console.log(`PASS ${rate}Hz -> 16000Hz, PCM framing, amplitude, flush`);
}
