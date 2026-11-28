const fs=require('fs'),path=require('path'),crypto=require('crypto'),{execFileSync,spawnSync}=require('child_process');
const root=__dirname,t=require('./src/narration-timeline.json');
const file=path.join(root,'output/TEAM10_Katie_Narrated_White.mp4');
const bin=path.join(root,'node_modules/@remotion/compositor-win32-x64-msvc');
const metadata=JSON.parse(execFileSync(path.join(bin,'ffprobe.exe'),['-v','error','-show_streams','-show_format','-of','json',file],{encoding:'utf8',windowsHide:true}));
const video=metadata.streams.find(s=>s.codec_type==='video'),audio=metadata.streams.find(s=>s.codec_type==='audio');
if(!video||!audio)throw Error('Missing video or narration track');
if(video.width!==1920||video.height!==1080||Number(video.nb_frames)!==t.totalFrames||video.avg_frame_rate!=='30/1')throw Error('Unexpected video dimensions or timeline');
const lastAudioEnd=Math.max(...t.clips.flatMap(c=>c.audioSlices.map(s=>(c.from+s.from+s.trimAfter-s.trimBefore)/30)));
if(Number(audio.duration)<lastAudioEnd-.05)throw Error('Audio track shorter than narration timeline');
const result=spawnSync(path.join(bin,'ffmpeg.exe'),['-hide_banner','-v','error','-xerror','-i',file,'-map','0:v:0','-map','0:a:0','-c:v','rawvideo','-c:a','pcm_s16le','-f','null','-'],{encoding:'utf8',windowsHide:true,maxBuffer:10*1024*1024});
fs.writeFileSync(path.join(root,'qa/narration/final-decode-errors.log'),result.stderr||'');
if(result.status!==0)throw Error(result.stderr||'Decode failed');
const wav=execFileSync(path.join(bin,'ffmpeg.exe'),['-hide_banner','-v','error','-i',file,'-map','0:a:0','-c:a','pcm_s16le','-f','wav','-'],{windowsHide:true,maxBuffer:128*1024*1024});
let pcm;for(let offset=12;offset+8<=wav.length;){const tag=wav.toString('ascii',offset,offset+4),size=wav.readUInt32LE(offset+4);if(tag==='data'){pcm=wav.subarray(offset+8,Math.min(wav.length,offset+8+size));break}offset+=8+size+(size&1)}
if(!pcm?.length)throw Error('Missing PCM data in decoded WAV');
let squareSum=0,peak=0,clippedSamples=0;for(let i=0;i<pcm.length;i+=2){const sample=pcm.readInt16LE(i);squareSum+=sample*sample;peak=Math.max(peak,Math.abs(sample));if(sample===32767||sample===-32768)clippedSamples++}
const peakDb=20*Math.log10(peak/32768),meanDb=10*Math.log10(squareSum/(pcm.length/2)/(32768*32768));
fs.writeFileSync(path.join(root,'qa/narration/final-audio-levels.log'),JSON.stringify({method:'decoded signed 16-bit PCM',peakDb,meanDb,clippedSamples},null,2));
if(clippedSamples!==0)throw Error('Clipped samples in narration track');
const stat=fs.statSync(file),hash=crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const report={file,bytes:stat.size,sha256:hash,video:{codec:video.codec_name,width:video.width,height:video.height,fps:video.avg_frame_rate,frames:Number(video.nb_frames),duration:Number(video.duration)},audio:{codec:audio.codec_name,sampleRate:audio.sample_rate,channels:audio.channels,duration:Number(audio.duration),expectedNarrationEnd:lastAudioEnd,peakDb,meanDb,clippedSamples},voice:t.voice,fullDecode:'passed',openingSeconds:t.clips[0].frames/30,challengeSeconds:t.clips[1].frames/30,alignment:{s1v4X:1330,cupCenterX:1330,occlusionCaptionX:1330}};
fs.writeFileSync(path.join(root,'qa/narration/final-verification.json'),JSON.stringify(report,null,2));
console.log(JSON.stringify(report,null,2));
