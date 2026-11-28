const fs=require('fs'),path=require('path'),{execFileSync}=require('child_process');
const root=__dirname,ff=path.join(root,'node_modules/@remotion/compositor-win32-x64-msvc/ffmpeg.exe'),probe=path.join(root,'node_modules/@remotion/compositor-win32-x64-msvc/ffprobe.exe');
const script=JSON.parse(fs.readFileSync(path.join(root,'src/narration-script.json'),'utf8'));
const crops=require('./src/crop-segments.json');
const run=(bin,args)=>execFileSync(bin,args,{encoding:'utf8',maxBuffer:12*1024*1024,windowsHide:true});
fs.mkdirSync(path.join(root,'qa/narration'),{recursive:true});
const timing=[];let start=0;
for(const clip of script){
 const input=path.join(root,'public/narration',clip.id+'.mp3'),output=path.join(root,'public/narration',clip.id+'.wav');
 if(!fs.existsSync(output)||fs.statSync(input).mtimeMs>fs.statSync(output).mtimeMs)run(ff,['-hide_banner','-v','error','-y','-i',input,'-af','loudnorm=I=-18:TP=-1.5:LRA=7','-ar','48000','-ac','1','-c:a','pcm_s16le',output]);
 const meta=JSON.parse(run(probe,['-v','error','-show_entries','format=duration','-of','json',output]));
 const duration=Number(meta.format.duration);
 let diagnostics='';try{execFileSync(ff,['-hide_banner','-i',output,'-af','silencedetect=n=-34dB:d=0.16','-c:a','pcm_s16le','-f','null','-'],{encoding:'utf8',windowsHide:true,stdio:['ignore','pipe','pipe']})}catch(e){diagnostics=e.stderr||''}
 // FFmpeg diagnostics are written to stderr even on success.
 if(!diagnostics){const {spawnSync}=require('child_process');diagnostics=spawnSync(ff,['-hide_banner','-i',output,'-af','silencedetect=n=-34dB:d=0.16','-c:a','pcm_s16le','-f','null','-'],{encoding:'utf8',windowsHide:true}).stderr||''}
 const intervals=[];let silenceStart=0;for(const line of diagnostics.split('\n')){let m=line.match(/silence_start: ([\d.]+)/);if(m)silenceStart=Number(m[1]);m=line.match(/silence_end: ([\d.]+) \| silence_duration: ([\d.]+)/);if(m)intervals.push({a:silenceStart,b:Number(m[1]),length:Number(m[2])})}
 fs.writeFileSync(path.join(root,'qa/narration',clip.id+'-silence.log'),diagnostics);
 const lead=intervals.find(s=>s.a<.1)?.b||0;
 const tail=intervals.find(s=>s.b>duration-.06)?.a||duration;
 const weights=clip.cues.map(c=>(c.spoken||c.en).replace(/\n/g,' ').split(/\s+/).length);
 const weightSum=weights.reduce((a,b)=>a+b,0);
 let accumulated=0;const cuts=[0];
 for(let i=0;i<weights.length-1;i++){
  accumulated+=weights[i];const ideal=lead+(tail-lead)*accumulated/weightSum;
  const candidates=intervals.filter(s=>s.a>cuts[cuts.length-1]+1.1&&s.b<tail-.7&&Math.abs((s.a+s.b)/2-ideal)<2.1);
  candidates.sort((a,b)=>(Math.abs((a.a+a.b)/2-ideal)-a.length*.6)-(Math.abs((b.a+b.b)/2-ideal)-b.length*.6));
  cuts.push(candidates.length?(candidates[0].a+candidates[0].b)/2:ideal);
 }
 cuts.push(duration);
 const audioDelay=clip.id==='12-demo-occlusion'?90:12;
 const sourceFrames=clip.sourceEnd===undefined?null:clip.sourceEnd-clip.sourceStart;
 const frames=Math.max(clip.id==='12-demo-occlusion'?767:sourceFrames||0,Math.ceil(duration*30)+audioDelay+24);
 const spread=sourceFrames!==null&&clip.id!=='12-demo-occlusion'&&clip.cues.length>1;
 const extra=spread?frames-audioDelay-24-Math.ceil(duration*30):0;
 const audioSlices=clip.cues.map((c,i)=>({from:audioDelay+Math.round(cuts[i]*30)+(spread?Math.round(extra*i/(clip.cues.length-1)):0),trimBefore:Math.round(cuts[i]*30),trimAfter:Math.round(cuts[i+1]*30)}));
 const cues=clip.cues.map((c,i)=>({en:c.en,cn:c.cn,from:audioSlices[i].from,to:i===clip.cues.length-1?frames-1:audioSlices[i+1].from}));
 let footageSegments=[];
 if(sourceFrames!==null){
  const raw=clip.id==='12-demo-occlusion'?[{a:853,b:1003,frames:150},{a:1003,b:1153,frames:450},{a:1153,b:1320,frames:167}]:crops.filter(p=>p.end>clip.sourceStart&&p.start<clip.sourceEnd).map(p=>({a:Math.max(p.start,clip.sourceStart),b:Math.min(p.end,clip.sourceEnd)}));
  let offset=0;footageSegments=raw.map((p,i)=>{const count=p.frames||((raw.length===1)?frames:p.b-p.a);const crop=crops.find(c=>p.a>=c.start&&p.a<c.end).crop;const part={from:offset,frames:count,sourceStart:p.a,sourceEnd:p.b,playbackRate:(p.b-p.a)/count,crop};offset+=count;return part});
  if(offset!==frames)throw Error('Footage duration mismatch '+clip.id);
 }
 timing.push({...clip,from:start,frames,audioDelay,audioDuration:duration,audio:'narration/'+clip.id+'.wav',audioSlices,footageSegments,cues,silences:intervals});
 start+=frames;
 console.log(JSON.stringify({clip:clip.id,from:timing[timing.length-1].from/30,seconds:frames/30,audio:duration,cueCuts:cuts.map(x=>+x.toFixed(2))}));
}
const result={fps:30,totalFrames:start,voice:{name:'Katie - Audiobook & Documentary Narrator',id:'m4hBEimiy2ffkQ0hHMVD',model:'Eleven v4',stability:.5,similarity:.75,cloneStrength:0,url:'https://elevenlabs.io/voices/m4hBEimiy2ffkQ0hHMVD'},clips:timing};
fs.writeFileSync(path.join(root,'src/narration-timeline.json'),JSON.stringify(result,null,2));
const stamp=f=>{let ms=Math.round(f/30*1000);const h=Math.floor(ms/3600000);ms%=3600000;const m=Math.floor(ms/60000);ms%=60000;const s=Math.floor(ms/1000);return [h,m,s].map(x=>String(x).padStart(2,'0')).join(':')+','+String(ms%1000).padStart(3,'0')};
let n=0;const srt=timing.flatMap(c=>c.cues.map(q=>`${++n}\n${stamp(c.from+q.from)} --> ${stamp(c.from+q.to)}\n${q.en}\n${q.cn}\n`)).join('\n');
fs.writeFileSync(path.join(root,'output/TEAM10_Katie_Bilingual.srt'),srt);
fs.writeFileSync(path.join(root,'output/TEAM10_Katie_English_Narration.txt'),script.map(c=>c.id+'\n'+c.cues.map(q=>(q.spoken||q.en).replace(/\n/g,' ')).join(' ')+'\n').join('\n'));
console.log('TOTAL_SECONDS',start/30);
