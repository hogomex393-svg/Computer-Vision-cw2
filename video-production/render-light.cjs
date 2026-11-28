const path=require('path');const fs=require('fs');
const {bundle}=require('@remotion/bundler');
const {selectComposition,renderStill,renderMedia,openBrowser}=require('@remotion/renderer');
(async()=>{
 const mode=process.argv[2]||'qa';const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
 const browserExecutable=process.env.REMOTION_BROWSER_EXECUTABLE||(fs.existsSync(chrome)?chrome:undefined);
 const serveUrl=await bundle({entryPoint:path.resolve('src/index.tsx'),outDir:path.resolve('qa/light-bundle')});
 const browser=await openBrowser('chrome',{browserExecutable,logLevel:'error'});
 try{
  const composition=await selectComposition({serveUrl,id:mode==='intro'?'Team10Intro':'Team10Full',browserExecutable,puppeteerInstance:browser,logLevel:'error'});
  if(mode==='qa'){
   for(const sec of [2,6,10,13,16,19,22,26,30,34,38,43,49,55,62,67,73,79,85,115,140,165]){
    await renderStill({serveUrl,composition,frame:Math.round(sec*30),output:path.resolve(`qa/light-${sec}.jpg`),imageFormat:'jpeg',jpegQuality:93,puppeteerInstance:browser,logLevel:'error'});console.log('LIGHT_QA',sec);
   }
  }else{
   let last=-1;const start=Date.now();const filename=mode==='preview'?'TEAM10_Animation_Preview.mp4':mode==='intro'?'TEAM10_Intro_Light_Bilingual.mp4':'TEAM10_Full_Light_Bilingual.mp4';
   await renderMedia({serveUrl,composition,codec:'h264',pixelFormat:'yuv420p',crf:18,x264Preset:'fast',concurrency:4,imageFormat:'jpeg',jpegQuality:95,outputLocation:path.resolve('output',filename),puppeteerInstance:browser,logLevel:'error',muted:true,...(mode==='preview'?{frameRange:[0,719]}:{}),onProgress:p=>{const b=Math.floor(p.progress*10);if(b>last){last=b;console.log(JSON.stringify({progress:Math.round(p.progress*100),frames:p.renderedFrames,seconds:Math.round((Date.now()-start)/1000)}))}}});
   console.log('LIGHT_RENDER_COMPLETE',filename);
  }
 }finally{await browser.close({silent:true})}
})().catch(e=>{console.error(e);process.exitCode=1});
