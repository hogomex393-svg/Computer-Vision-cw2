const path=require('path');
const fs=require('fs');
const {bundle}=require('@remotion/bundler');
const {selectComposition,renderStill,renderMedia,openBrowser}=require('@remotion/renderer');

(async()=>{
  const mode=process.argv[2]||'qa';
  const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
  const browserExecutable=process.env.REMOTION_BROWSER_EXECUTABLE||(fs.existsSync(chrome)?chrome:undefined);
  let serveUrl=path.resolve('qa/bundle');
  {
    console.log('Bundling local Remotion composition');
    serveUrl=await bundle({entryPoint:path.resolve('src/index.tsx'),outDir:serveUrl});
  }
  const browser=await openBrowser('chrome',{browserExecutable,logLevel:'error'});
  try{
    const composition=await selectComposition({serveUrl,id:'CW2Full',browserExecutable,puppeteerInstance:browser,logLevel:'error'});
    if(mode==='qa'){
      for(const sec of [2,10,17,22,26,30,34,38,43,50,56,62,67,73,79,85,115,125,140,165]){
        await renderStill({serveUrl,composition,frame:Math.round(sec*30),output:path.resolve(`qa/frame-${sec}.jpg`),imageFormat:'jpeg',jpegQuality:92,puppeteerInstance:browser,logLevel:'error'});
        console.log('QA frame',sec);
      }
    }else{
      const target=mode==='intro'?await selectComposition({serveUrl,id:'CW2Intro',browserExecutable,puppeteerInstance:browser,logLevel:'error'}):composition;
      let last=-1;
      const started=Date.now();
      await renderMedia({serveUrl,composition:target,codec:'h264',pixelFormat:'yuv420p',crf:18,x264Preset:'fast',concurrency:4,imageFormat:'jpeg',jpegQuality:95,outputLocation:path.resolve(mode==='intro'?'output/CW2_Intro_Bilingual.mp4':'output/CW2_Full_Bilingual.mp4'),puppeteerInstance:browser,logLevel:'error',muted:true,onProgress:(p)=>{
        const bucket=Math.floor(p.progress*20);
        if(bucket>last){last=bucket;console.log(JSON.stringify({progress:Math.round(p.progress*100),rendered:p.renderedFrames,encoded:p.encodedFrames,elapsed_seconds:Math.round((Date.now()-started)/1000)}));}
      }});
      console.log('RENDER_COMPLETE');
    }
  }finally{await browser.close({silent:true});}
})().catch(e=>{console.error(e);process.exitCode=1;});
