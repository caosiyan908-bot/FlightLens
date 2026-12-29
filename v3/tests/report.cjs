const {chromium}=require("playwright");
const {pathToFileURL}=require("url");
const fs=require("fs"),path=require("path");
const assert=require("node:assert/strict");
const cwd=process.cwd(), out=path.resolve(".work/v3");
const url=f=>pathToFileURL(path.resolve(f)).href;
(async()=>{
const profile=fs.mkdtempSync(path.join(out,"qa-"));
const browser=await chromium.launchPersistentContext(profile,{viewport:{width:1340,height:880},offline:true,downloadsPath:out,
    executablePath:"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",headless:true,
    args:["--disable-background-networking","--no-first-run","--disable-gpu","--disable-sync","--disable-crash-reporter"]});
try{
const p=await browser.newPage();
const errors=[];p.on('pageerror',e=>errors.push(e.message));p.setDefaultTimeout(5000);
await p.goto(url('v3/FlightLens.html'));
const snap=async name=>p.screenshot({path:path.join(out,name+'.png'),fullPage:true});
await snap('report1');
await p.click('#p95');assert.match(await p.innerText('#devices'),/10.56/);
await p.click('[data-page="1"]');await p.click('#reserve');assert.match(await p.innerText('#scope'),/159/);
await p.focus('#weight');await p.keyboard.press('End');assert.match(await p.innerText('#verdict'),/默认策略的总代价/);
await snap('report2');await p.click('[data-page="2"]');assert.match(await p.innerText('#jobs'),/4.670/);
await p.setViewportSize({width:390,height:844});await snap('report3');
for(let n of [1,0]){await p.click('[data-page="'+n+'"]');assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),390)}
assert.deepEqual(errors,[]);console.log("All dashboard checks passed"); }finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1});
