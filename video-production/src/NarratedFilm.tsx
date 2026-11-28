import React from 'react';
import {AbsoluteFill,Audio,OffthreadVideo,Sequence,staticFile,useCurrentFrame} from 'remotion';
import {RetimedEditorialScene} from './EditorialFilm';
import timeline from './narration-timeline.json';

const font='"Times New Roman", "SimSun", serif';
type Clip=typeof timeline.clips[number];
const FootagePart=({part}:{part:Clip['footageSegments'][number]})=>{
 const [x,y,w,h]=part.crop,scale=Math.min(1720/w,770/h),width=w*scale,height=h*scale;
 return <AbsoluteFill style={{background:'#fff'}}><div style={{position:'absolute',left:(1920-width)/2,top:(870-height)/2,width,height,overflow:'hidden'}}>
  <OffthreadVideo src={staticFile('demo_video.mp4')} trimBefore={part.sourceStart} trimAfter={part.sourceEnd} playbackRate={part.playbackRate} muted style={{position:'absolute',left:-x*scale,top:-y*scale,width:1920*scale,height:1080*scale,maxWidth:'none',maxHeight:'none'}}/>
 </div></AbsoluteFill>;
};
const Subtitles=()=>{
 const frame=useCurrentFrame(),clip=timeline.clips.find(c=>frame>=c.from&&frame<c.from+c.frames);
 const cue=clip?.cues.find(c=>frame-clip.from>=c.from&&frame-clip.from<c.to);
 return <div style={{position:'absolute',left:0,bottom:0,width:1920,height:210,background:'#fff',borderTop:'1px solid #d7e0d8',boxSizing:'border-box',display:'flex',alignItems:'center',justifyContent:'center',zIndex:20,fontFamily:font,fontStyle:'normal',transform:'none'}}>
  {cue&&<div style={{width:1760,textAlign:'center'}}><div lang="en" style={{whiteSpace:'pre-line',fontSize:32,lineHeight:'40px',fontWeight:400,color:'#193b40'}}>{cue.en}</div><div lang="zh-CN" style={{whiteSpace:'pre-line',fontSize:35,lineHeight:'45px',fontWeight:400,marginTop:9,color:'#41615e'}}>{cue.cn}</div></div>}
 </div>;
};
export const narratedFrames=timeline.totalFrames;
export const NarratedFilm=()=> <AbsoluteFill style={{fontFamily:font,fontStyle:'normal',color:'#193b40',background:'#fff'}}>
 {timeline.clips.map(clip=><Sequence key={clip.id} from={clip.from} durationInFrames={clip.frames}>
  {clip.scene!==undefined?<RetimedEditorialScene index={clip.scene} oldFrames={clip.oldFrames!} newFrames={clip.frames}/>:clip.footageSegments.map(part=><Sequence key={part.from} from={part.from} durationInFrames={part.frames}><FootagePart part={part}/></Sequence>)}
  {clip.audioSlices.map(slice=><Sequence key={slice.from} from={slice.from} durationInFrames={slice.trimAfter-slice.trimBefore}><Audio src={staticFile(clip.audio)} trimBefore={slice.trimBefore} trimAfter={slice.trimAfter} volume={1}/></Sequence>)}
 </Sequence>)}
 <Subtitles/>
 </AbsoluteFill>;
