const path=require('path'),fs=require('fs');
const {bundle}=require('@remotion/bundler');
const {selectComposition,renderStill,renderMedia,openBrowser}=require('@remotion/renderer');
(async()=>{
 const mode=process.argv[2]||'qa';
 const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
 const browserExecutable=process.env.REMOTION_BROWSER_EXECUTABLE||(fs.existsSync(chrome)?chrome:undefined);
 const serveUrl=await bundle({entryPoint:path.resolve('src/index.tsx'),outDir:path.resolve('qa/times-revision/bundle')});
 const browser=await openBrowser('chrome',{browserExecutable,logLevel:'error'});
 try{
  const composition=await selectComposition({serveUrl,id:mode==='intro'?'Team10EditorialIntro':'Team10Editorial',puppeteerInstance:browser,logLevel:'error'});
  if(mode==='qa'){
   for(const sec of [2,6,13,16,19,29,30,32,34,35.5,62,67,80.8,84,110,115,125,132,140,158,160,168]){
    await renderStill({serveUrl,composition,frame:Math.round(sec*30),output:path.resolve(`qa/times-revision/frame-${sec}.jpg`),imageFormat:'jpeg',jpegQuality:95,puppeteerInstance:browser,logLevel:'error'});
    console.log('EDITORIAL_QA',sec);
   }
  }else{
   let last=-1;const start=Date.now();
   await renderMedia({serveUrl,composition,codec:'h264',pixelFormat:'yuv420p',crf:18,x264Preset:'fast',concurrency:4,imageFormat:'jpeg',jpegQuality:95,outputLocation:path.resolve(mode==='intro'?'output/TEAM10_Times_Intro_White.mp4':'output/TEAM10_Times_Aligned_White.mp4'),puppeteerInstance:browser,logLevel:'error',muted:true,onProgress:p=>{const b=Math.floor(p.progress*10);if(b>last){last=b;console.log(JSON.stringify({progress:Math.round(p.progress*100),frames:p.renderedFrames,seconds:Math.round((Date.now()-start)/1000)}))}}});
   console.log('EDITORIAL_RENDER_COMPLETE');
  }
 }finally{await browser.close({silent:true})}
})().catch(e=>{console.error(e);process.exitCode=1});
