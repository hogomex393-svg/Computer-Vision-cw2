const path=require('path'),fs=require('fs');
const {bundle}=require('@remotion/bundler');
const {selectComposition,renderStill,renderMedia,openBrowser}=require('@remotion/renderer');
const timeline=require('./src/narration-timeline.json');
(async()=>{
 const mode=process.argv[2]||'full';
 fs.mkdirSync('qa/narration',{recursive:true});
 const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
 const serveUrl=await bundle({entryPoint:path.resolve('src/index.tsx'),outDir:path.resolve('qa/narration/bundle')});
 const browser=await openBrowser('chrome',{browserExecutable:chrome,logLevel:'error'});
 try{
  const composition=await selectComposition({serveUrl,id:'Team10KatieNarrated',puppeteerInstance:browser,logLevel:'error'});
  if(mode==='qa'){
   for(const clip of timeline.clips){
    const offset=clip.scene===8?Math.round(clip.frames*.55):Math.round(clip.frames*.6);
    await renderStill({serveUrl,composition,frame:clip.from+offset,output:path.resolve('qa/narration/'+clip.id+'.png'),imageFormat:'png',puppeteerInstance:browser,logLevel:'error'});
    console.log('NARRATION_QA',clip.id);
   }
  }else{
   let last=-1;const start=Date.now();
   await renderMedia({serveUrl,composition,codec:'h264',audioCodec:'aac',audioBitrate:'192k',pixelFormat:'yuv420p',crf:18,x264Preset:'fast',concurrency:4,imageFormat:'jpeg',jpegQuality:95,outputLocation:path.resolve('output/TEAM10_Katie_Narrated_White.mp4'),puppeteerInstance:browser,logLevel:'error',onProgress:p=>{const percent=Math.floor(p.progress*100);if(percent>=last+3){last=percent;console.log(JSON.stringify({progress:percent,frames:p.renderedFrames,seconds:Math.round((Date.now()-start)/1000)}))}}});
   console.log('NARRATED_RENDER_COMPLETE');
  }
 }finally{await browser.close({silent:true})}
})().catch(e=>{console.error(e);process.exitCode=1});
