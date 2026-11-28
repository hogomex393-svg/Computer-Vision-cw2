const path=require('path');
const {openBrowser,selectComposition,renderStill}=require('@remotion/renderer');
(async()=>{
 const serveUrl=path.resolve('qa/light-bundle');
 const browser=await openBrowser('chrome',{browserExecutable:'C:/Program Files/Google/Chrome/Application/chrome.exe',logLevel:'error'});
 try{
  const composition=await selectComposition({serveUrl,id:'Team10Full',puppeteerInstance:browser,logLevel:'error'});
  for(const second of [16,22,67,73]){
   await renderStill({serveUrl,composition,frame:second*30,output:path.resolve(`qa/aligned-${second}.jpg`),imageFormat:'jpeg',jpegQuality:94,puppeteerInstance:browser,logLevel:'error'});
   console.log('ALIGNED_CHECK',second);
  }
 }finally{await browser.close({silent:true})}
})().catch(e=>{console.error(e);process.exitCode=1});
