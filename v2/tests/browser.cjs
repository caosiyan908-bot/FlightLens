const {chromium}=require("playwright");
const {pathToFileURL}=require("url");
const fs=require("fs"),path=require("path");
const assert=require("node:assert/strict");
const cwd=process.cwd(), out=path.resolve(".work/v2");
const url=f=>pathToFileURL(path.resolve(f)).href;
(async()=>{
const profile=fs.mkdtempSync(path.join(out,"qa-"));
const browser=await chromium.launchPersistentContext(profile,{viewport:{width:1340,height:880},offline:true,downloadsPath:out,
    executablePath:"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",headless:true,
    args:["--disable-background-networking","--no-first-run","--disable-gpu","--disable-sync","--disable-crash-reporter"]});
try{
const p=await browser.newPage(), errors=[];
p.on("pageerror",e=>errors.push(e.message));
p.setDefaultTimeout(4500);
async function snap(name){await p.screenshot({path:path.join(out,name+".png"),fullPage:true})}
async function exportTo(name){
 const wait=p.waitForEvent("download");
 await p.click("#download");
 const file=await wait,target=path.join(out,name+".json");
 await file.saveAs(target);
 return JSON.parse(fs.readFileSync(target,"utf8"));
}
await p.goto(url("v2/FlightLens.html"));
await p.waitForSelector("#wipe");
await snap("cases");
await p.click("#scenes button:nth-child(4)");
await p.focus("#wipe");await p.keyboard.press("End");
await p.click("#inspect");await p.waitForSelector(".row");
await snap("viewer");
await p.click("#truth");
await p.click("#next");
await p.click("#plus");
await p.click("#prev");
await p.click("#tabStudy");
await snap("study");
await p.click("[data-pct='10']");
assert.match(await p.innerText("#sample"),/161 /);
await p.focus("#cost");
await p.keyboard.press("Home");
assert.match(await p.innerText("#choice"),/随机补扫/);
await p.click("#tabQueue");await p.click("#finish");
const sample=await exportTo("demo");
assert.equal(sample.demo,true);
await p.reload();await p.click("#tabQueue");
assert.match(await p.innerText("#done"),/1 [/] 20/);
await p.selectOption("#filter","ok");
assert.equal(await p.locator(".row").count(),1);
await p.selectOption("#filter","all");
await p.selectOption("#sort","weak");
await p.setViewportSize({width:390,height:844});
await snap("mobile");
assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),390);
await p.setViewportSize({width:1340,height:880});
await p.goto(url(process.argv[2]));
assert.equal(await p.locator("#truthLabel").isVisible(),false);
const n=Number(await p.innerText("#pc"))+Number(await p.innerText("#vc"));
await p.click("#human");
const rect=await p.locator("#screen").boundingBox();
const x=rect.x+rect.width*.48,y=rect.y+rect.height*.57;
await p.mouse.move(x,y);await p.mouse.down();await p.mouse.move(x+12,y+15,{steps:6});await p.mouse.up();
assert.equal(Number(await p.innerText("#pc"))+Number(await p.innerText("#vc")),n+1);
await p.mouse.click(x+5,y+6);await p.click("#change");
await p.mouse.click(x+5,y+6);await p.click("#remove");await p.click("#undo");
await p.click("#finish");
const result=await exportTo("review");
assert.equal(result.reviewed.length,1);
assert.equal(result.reviewed[0].boxes.length,n+1);
assert.equal(result.reviewed[0].boxes.at(-1)[4],1);
await p.goto(url("v2/FlightLens-评测.html"));
await p.click("[data-pct='30']");
assert.match(await p.innerText("#sample"),/483 /);
assert.equal(await p.locator("#tabQueue").isVisible(),false);
assert.deepEqual(errors,[]);
console.log("OK: offline replay, budget, cost, persistence, mobile, edits, feedback");
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
