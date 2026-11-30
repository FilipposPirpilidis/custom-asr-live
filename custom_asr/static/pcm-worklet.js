// Weighted averaging resampler: handles 44.1/48kHz input and emits PCM16/16kHz.
class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super(); this.ratio=sampleRate/16000; this.weight=0; this.sum=0;
    this.frame=new ArrayBuffer(640); this.view=new DataView(this.frame); this.count=0; this.stopped=false; this.blocks=0;
    this.port.onmessage=({data})=>{if(data==='finish'){
      if(this.weight>0)this.sample(this.sum/this.weight);
      if(this.count)this.emit();
      this.stopped=true;this.port.postMessage({type:'flushed'});
    }};
  }
  emit(){this.port.postMessage({type:'audio',buffer:this.frame},[this.frame]);this.frame=new ArrayBuffer(640);this.view=new DataView(this.frame);this.count=0;}
  sample(value){this.view.setInt16(this.count*2,Math.round(Math.max(-1,Math.min(1,value))*(value<0?32768:32767)),true);if(++this.count===320)this.emit();}
  process(inputs){if(this.stopped)return false;const channels=inputs[0];if(!channels?.length)return true;
    let energy=0;
    for(let i=0;i<channels[0].length;i++){
      let value=0;for(const channel of channels)value+=channel[i]/channels.length;energy+=value*value;
      let remaining=1;
      while(remaining>1e-8){const take=Math.min(remaining,this.ratio-this.weight);this.sum+=value*take;this.weight+=take;remaining-=take;
        if(this.weight>=this.ratio-1e-8){this.sample(this.sum/this.ratio);this.weight=0;this.sum=0;}}
    }
    if(++this.blocks%12===0)this.port.postMessage({type:'level',value:Math.sqrt(energy/channels[0].length)});
    return true;
  }
}
registerProcessor('pcm-capture',PCMProcessor);
