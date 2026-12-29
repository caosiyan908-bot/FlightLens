"use strict";
const $=id=>document.getElementById(id);
const data=JSON.parse($("data").textContent), items=data.items;
const key="flightlens:3:"+data.batch, canvas=$("screen"), ctx=canvas.getContext("2d");
let i=0, mode=-1, chosen=-1, scale=1, dx=0, dy=0, drag=null, historyStack=[], photo=new Image();
let state={}, timer;
const row=()=>items[i], current=()=>state[i]?.boxes || row().boxes;
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const fmt=v=>v.toFixed(2)+"%";
const num=x=>Math.round(x).toLocaleString("en-US");
function note(s){
  $("toast").textContent=s;
  clearTimeout(timer);
  timer=setTimeout(()=>$("toast").textContent="",3000);
}
try{state=JSON.parse(localStorage.getItem(key)||"{}") || {}}catch{note("浏览器不支持本地记忆，离开前请先导出")}
function update(){
  try{localStorage.setItem(key,JSON.stringify(state))}catch{note("浏览器未能保存，请先导出")}
  list(); refresh(); paint();
}
function visible(){
  const field=$("sort").value,filter=$("filter").value;
  const val=r=>field==="boxes"?r.boxes.length:r[field];
  return items.map((_,k)=>k)
     .filter(k=>filter==="all" || (filter==="ok")===Boolean(state[k]?.done))
     .sort((a,b)=>val(items[b])-val(items[a]) || a-b);
}
function list(){
  const n=items.filter((_,k)=>state[k]?.done).length;
  $("done").textContent=n+" / "+items.length+" 张";
  $("progress").style.width=(n/items.length*100)+"%";
  $("download").disabled=n===0;
  const el=$("list"), pos=el.scrollTop, left=el.scrollLeft;
  el.replaceChildren();
  for(const k of visible()){
    const r=items[k], button=document.createElement("button");
    button.className="row"+(i===k?" active":"");
    const pic=new Image(); pic.src=r.thumbnail;pic.alt="";
    const div=document.createElement("div"), title=document.createElement("strong");
    const caption=document.createElement("span");
    title.textContent="#"+String(r.rank).padStart(4,"0")+(state[k]?.done?"  ✓":"");
    if(state[k]?.done)title.className="ok";
    caption.textContent=r.boxes.length+" 框 · "+r.weak+" 弱候选";
    div.append(title,caption);button.append(pic,div);
    button.title=r.name;button.onclick=()=>openItem(k);
    el.append(button);
  }
  if(!el.childElementCount)el.innerHTML='<div id="empty">这里暂无影像</div>';
  el.scrollTop=pos;el.scrollLeft=left;
}
function refresh(){
  const r=row(), b=current();
  $("rank").textContent="初筛 #"+r.rank+" / "+data.size+"　·　"+r.wh.join(" × ");
  $("name").textContent=r.name;
  $("pc").textContent=b.filter(x=>x[5]===0).length;
  $("vc").textContent=b.filter(x=>x[5]===1).length;
  $("finish").textContent=state[i]?.done?"重新复核":"完成复核 ✓";
  $("change").disabled=$("remove").disabled=chosen<0;
  $("undo").disabled=!historyStack.length;
  const order=visible(),at=order.indexOf(i);
  $("prev").disabled=at<=0;$("next").disabled=at<0||at===order.length-1;
  ["pick","human","car"].forEach((id,j)=>$(id).classList.toggle("active",mode===j-1));
  canvas.style.cursor=mode<0?"grab":"crosshair";
  $("advice").textContent=mode===-1?
     "滚轮缩放，拖动平移。点框可改类别或删除，选「＋」后拖动补框。":
     "拖动绘制"+(mode?"车辆":"行人")+"框。Esc 返回选择，Ctrl + Z 撤回。";
  $("explain").textContent="初筛预估错漏约 "+num(r.risk)+" 个 · 弱候选 "+r.weak+" 个（0.025 ≤ 分数 < 0.25） · 排序仅作用于本包";
  if(data.demo && $("truth").checked){
    $("explain").textContent="初始结果对照　红色虚线为漏检 "+r.miss.length+" 个，粉色实线为误报 "+r.status.filter(x=>x===0).length+" 个。编辑不改变原始评测。";
  }
}
function openItem(k){
  if(k==null || !items[k])return;
  i=k;historyStack=[];mode=-1;chosen=-1;drag=null;
  photo=new Image();photo.onload=fit;photo.src=row().thumbnail;
  list();refresh();fit();
  document.querySelector(".row.active")?.scrollIntoView({block:"nearest",inline:"nearest"});
}
function geometry(){
  const [w,h]=row().wh;
  const s=scale*Math.min(canvas.clientWidth/w,canvas.clientHeight/h);
  dx=clamp(dx,-Math.max(0,(w*s-canvas.clientWidth)/2),Math.max(0,(w*s-canvas.clientWidth)/2));
  dy=clamp(dy,-Math.max(0,(h*s-canvas.clientHeight)/2),Math.max(0,(h*s-canvas.clientHeight)/2));
  return [s,(canvas.clientWidth-s*w)/2+dx,(canvas.clientHeight-s*h)/2+dy];
}
function fit(){scale=1;dx=dy=0;paint()}
function zoom(f,x=canvas.clientWidth/2,y=canvas.clientHeight/2){
  const [old,ox,oy]=geometry();
  const target=clamp(scale*f,1,16);
  const s=old*target/scale;scale=target;
  dx=x-(x-ox)*s/old-(canvas.clientWidth-s*row().wh[0])/2;
  dy=y-(y-oy)*s/old-(canvas.clientHeight-s*row().wh[1])/2;
  paint();
}
function paint(){
  const ratio=window.devicePixelRatio||1;
  canvas.width=Math.round(canvas.clientWidth*ratio);
  canvas.height=Math.round(canvas.clientHeight*ratio);
  if(!items.length || !photo.naturalWidth)return;
  ctx.scale(ratio,ratio);
  const [s,x,y]=geometry(), [w,h]=row().wh;
  ctx.drawImage(photo,x,y,w*s,h*s);
  function box(b,color,width=1.6,dash=false){
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash?[4,3]:[]);
    ctx.strokeRect(x+b[0]*s,y+b[1]*s,(b[2]-b[0])*s,(b[3]-b[1])*s);
  }
  const compare=data.demo && $("truth").checked;
  if($("show").checked)current().forEach((b,j)=>{
    const fp=compare && b[7]!==-1 && row().status[b[7]??j]===0;
    box(b,fp?"#ff53ac":b[5]===0?"#ffbd47":"#1effcb",j===chosen?3:1.5);
  });
  if(compare)row().miss.forEach(b=>box(b,"#ff5757",1.6,true));
  if(chosen>=0 && $("show").checked){
    const b=current()[chosen];
    box(b,"white",2,true);
    const u=clamp(x+b[0]*s,0,Math.max(0,canvas.clientWidth-96)),v=clamp(y+b[1]*s-25,1,canvas.clientHeight-24);
    ctx.fillStyle="#0d2732";ctx.fillRect(u,v,96,23);ctx.fillStyle="white";ctx.font="12px sans-serif";
    ctx.fillText((b[5]?"车辆 ":"行人 ")+(b[4]==null?"已编辑":fmt(b[4]*100)),u+6,v+16);
  }
  if(drag?.type==="draw")box([...drag.start,...drag.end],"white",2,true);
}
function point(e){
  const rect=canvas.getBoundingClientRect(),[s,x,y]=geometry();
  return [clamp((e.clientX-rect.left-x)/s,0,row().wh[0]),clamp((e.clientY-rect.top-y)/s,0,row().wh[1])];
}
function selectMode(m){
  mode=m;chosen=-1;drag=null;$("show").checked=true;refresh();paint();
}
function edit(fn){
  historyStack.push(state[i]);
  if(historyStack.length>60)historyStack.shift();
  const a=current().map((b,j)=>[...b.slice(0,7),b[7]??j]);
  fn(a);state[i]={boxes:a,done:false};chosen=-1;update();
}
canvas.onpointerdown=e=>{
  if(e.button!==0)return;
  canvas.setPointerCapture(e.pointerId);
  const p=point(e);
  drag=mode>=0?{type:"draw",start:p,end:p}:{type:"pan",x:e.clientX,y:e.clientY,dx,dy};
};
canvas.onpointermove=e=>{
  if(!drag)return;
  if(drag.type==="draw")drag.end=point(e);
  else{dx=drag.dx+e.clientX-drag.x;dy=drag.dy+e.clientY-drag.y}
  paint();
};
canvas.onpointercancel=()=>{drag=null;paint()};
canvas.onpointerup=e=>{
  if(!drag)return;
  const d=drag;drag=null;
  const [x,y]=point(e);
  if(d.type==="draw"){
    const [a,b]=d.start;
    if(Math.abs(x-a)>=2&&Math.abs(y-b)>=2){
      edit(arr=>arr.push([Math.min(a,x),Math.min(b,y),Math.max(a,x),Math.max(b,y),null,mode,0,-1]));
      selectMode(-1);
    }else{note("请拖动绘制有效矩形");paint()}
  }else if(Math.hypot(e.clientX-d.x,e.clientY-d.y)<4){
    chosen=-1;let min=Infinity;
    if($("show").checked)current().forEach(([l,t,r,b],j)=>{
      if(l<=x&&x<=r&&t<=y&&y<=b&&(r-l)*(b-t)<min){chosen=j;min=(r-l)*(b-t)}
    });
    refresh();paint();
  }
};
canvas.onwheel=e=>{e.preventDefault();zoom(e.deltaY<0?1.25:.8,e.offsetX,e.offsetY)};
$("fit").onclick=fit;$("plus").onclick=()=>zoom(1.5);$("minus").onclick=()=>zoom(1/1.5);
$("show").onchange=$("truth").onchange=()=>{chosen=-1;refresh();paint()};
$("change").onclick=()=>chosen>=0&&edit(a=>{a[chosen][5]=1-a[chosen][5];a[chosen][4]=null;a[chosen][7]=-1});
$("remove").onclick=()=>chosen>=0&&edit(a=>a.splice(chosen,1));
$("undo").onclick=()=>{if(historyStack.length){state[i]=historyStack.pop();chosen=-1;update()}};
["pick","human","car"].forEach((id,j)=>$(id).onclick=()=>selectMode(j-1));
$("filter").onchange=$("sort").onchange=()=>{const a=visible();if(a.length)openItem(a[0]);else{list();refresh()}};
function step(d){const order=visible();openItem(order[order.indexOf(i)+d])}
$("next").onclick=()=>step(1);$("prev").onclick=()=>step(-1);
$("finish").onclick=()=>{
  const done=!state[i]?.done;
  state[i]={boxes:current(),done};
  update();
  if(done){
    const order=visible().filter(j=>!state[j]?.done);
    if(order.length)openItem(order[0]);
    else{note("当前列表复核完毕，可导出结果");$("filter").value="all";list();refresh()}
  }else if($("filter").value==="ok"){$("filter").value="all";list();refresh()}
};
$("download").onclick=()=>{
  const reviewed=items.flatMap((r,j)=>state[j]?.done?[{name:r.name,sha:r.sha,wh:r.wh,
        boxes:state[j].boxes.map(b=>[...b.slice(0,4),b[5]])}]:[]);
  if(!reviewed.length)return;
  const blob=new Blob([JSON.stringify({schema:1,batch:data.batch,policy:data.policy,demo:data.demo,reviewed})],
                       {type:"application/json"});
  const a=document.createElement("a");a.download="review-"+data.batch.slice(0,10)+".json";
  a.href=URL.createObjectURL(blob);a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
};
document.addEventListener("keydown",e=>{
  if($("queue").hidden||e.target.tagName==="SELECT")return;
  if(e.key==="Escape")selectMode(-1);
  if(e.key==="ArrowLeft")$("prev").click();
  if(e.key==="ArrowRight")$("next").click();
  if(e.key==="Delete")$("remove").click();
  if(e.ctrlKey&&e.key.toLowerCase()==="z"){e.preventDefault();$("undo").click()}
});
new ResizeObserver(()=>paint()).observe(canvas);
function tab(t){
  for(const [v,k] of [["queue","Queue"],["study","Study"],["cases","Cases"]]){
    $(v).hidden=t!==v;
    $("tab"+k).classList.toggle("active",t===v);
  }
  $("download").hidden=t!=="queue";
  if(t==="queue" && items.length)requestAnimationFrame(paint);
}
$("tabQueue").onclick=()=>tab("queue");$("tabStudy").onclick=()=>tab("study");
$("tabCases").onclick=()=>tab("cases");
$("source").textContent=data.demo?(items.length?"本地回放 · 20 张样例":"仅含汇总数据"):"本地批次 · "+items.length+" 张";
$("truthLabel").hidden=$("tabCases").hidden=$("tabStudy").hidden=!data.demo;
if(items.length)openItem(0);
if(data.demo && items.length){
  const cases=[[184,"广场","人群密集，局部补扫找回更多行人。"],[322,"路口","放大后可分辨更多相邻目标。"],
               [221,"夜间","暗光下补扫仍漏掉多数目标。"],[46,"楼群","弱候选很多，补扫后误报明显增加。"]];
  let scene, pic;
  const split=$("split"), g=split.getContext("2d");
  function draw(){
    if(!pic?.naturalWidth||!split.clientWidth)return;
    const ratio=window.devicePixelRatio||1,W=split.clientWidth,H=split.clientHeight;
    split.width=W*ratio;split.height=H*ratio;g.scale(ratio,ratio);
    const [w,h]=scene.wh, s=Math.min(W/w,H/h), x=(W-w*s)/2,y=(H-h*s)/2;
    const cut=W*Number($("wipe").value)/100;
    g.drawImage(pic,x,y,w*s,h*s);
    function mark(b,color,dashed=false){
      g.setLineDash(dashed?[3,2]:[]);g.lineWidth=dashed?1.25:1.7;g.strokeStyle=color;
      g.strokeRect(x+s*b[0],y+s*b[1],(b[2]-b[0])*s,(b[3]-b[1])*s);
    }
    for(const [src,start,end] of [[scene,0,cut],[scene.zoomed,cut,W]]){
      g.save();g.beginPath();g.rect(start,0,end-start,H);g.clip();
      src.miss.forEach(b=>mark(b,"#ffba42",true));
      src.boxes.forEach((b,j)=>{if(src.status[j]>=0)mark(b,src.status[j]?"#20ffd3":"#ff4393")});
      g.restore();
    }
    g.fillStyle="white";g.fillRect(cut-1,0,2,H);
    $("knob").style.left=$("wipe").value+"%";
  }
  function showScene(k){
    const [id,title,note]=cases[k];
    scene=items.find(r=>r.rank===id);
    pic=new Image();pic.onload=draw;pic.src=scene.thumbnail;
    const after=scene.zoomed;
    const cnt=(r,v)=>r.status.filter(f=>f===v).length;
    $("delta").innerHTML=[["正确检出",cnt(scene,1),cnt(after,1)],["漏检",scene.miss.length,after.miss.length],["误报",cnt(scene,0),cnt(after,0)]]
      .map(([name,x,y])=>"<div>"+name+"<b>"+x+" → "+y+"</b></div>").join("")+"<small>拖动竖线查看变化</small>";
    $("caseNote").textContent="初筛 #"+id+" · "+note;
    [...$("scenes").children].forEach((b,j)=>b.classList.toggle("active",j===k));
    $("wipe").value=48;draw();
  }
  for(const [j,c] of cases.entries()){
    const b=document.createElement("button");b.textContent=c[1];b.onclick=()=>showScene(j);$("scenes").append(b);
  }
  $("inspect").onclick=()=>{$("filter").value="all";tab("queue");openItem(items.indexOf(scene))};
  $("wipe").oninput=draw;new ResizeObserver(draw).observe(split);
  tab("cases");showScene(0);
}else if(!items.length){document.body.classList.add("noPhotos");tab("study")}
if(data.demo){
  const d=data.study, m=d.metrics;
  const names={coco:"通用模型 · 0.25",aerial:"航拍微调 · 0.25",operating:"分类阈值 · 整图",
    uniform_expected:"随机补扫 20%（期望）",priority_tiles:"优先补扫 20%",full_tiles:"全部补扫"};
  const sel=m.priority_tiles,rand=m.uniform_expected;
  $("study").innerHTML=`
   <small>VISDRONE 2019　/　DET TEST-DEV　 ·　${num(d.images)} 张影像　 ·　${num(sel.gt)} 个人车标注</small>
   <h1>同样的推理次数，补扫哪些照片？</h1>
   <div class="stats">
    <div>优先补扫 · 总推理次数<strong>${num(d.calls.priority_tiles)}</strong></div>
    <div>相对随机 · 少漏目标约<strong>${num(rand.fn-sel.fn)}</strong></div>
    <div>相对随机 · 新增误报约<strong>+${num(sel.fp-rand.fp)}</strong></div>
    <div>小目标召回率变化<strong>+${(sel.small_recall-rand.small_recall).toFixed(2)} pp</strong></div>
   </div>
   <div class="card"><div class="line"><h3>补扫决策试算</h3><small>固定 322 张，每张补扫两个局部区域</small></div>
    <div class="controls" style="margin-top:14px"><span>漏检一次相当于</span>
    <input type="range" id="cost" min="0" max="5" step=".05" value="1">
    <b id="price"></b> 次误报的处理成本</div>
    <div class="hint" id="choice"></div>
   </div>
   <div class="card"><h3>模型与补扫策略对照</h3>
   <table><thead><tr><th>检测方案</th><th>推理次数</th><th>精确率</th><th>召回率</th><th>F1</th><th>小目标召回</th><th>误报</th><th>漏检</th></tr></thead>
   <tbody>${Object.entries(names).map(([k,v])=>`<tr class="${k==="priority_tiles"?"accent":""}"><td>${v}</td>
   <td>${num(d.calls[k])}</td>${["precision","recall","f1","small_recall"].map(j=>"<td>"+fmt(m[k][j])+"</td>").join("")}
   <td>${num(m[k].fp)}</td><td>${num(m[k].fn)}</td></tr>`).join("")}</tbody></table>
   <p class="hint">前两行采用相同的 0.25 阈值。其余方案采用验证集选定的行人 / 车辆阈值 ${d.cut.join(" / ")}，随机补扫使用期望计数计算，显示取整。小目标按原图面积 &lt; 32² 像素统计。固定 640 输入、同类 IoU ≥ 0.5，自定义两类指标。<br>
   验证集的 85% 精确率目标在 test-dev 未达成。单次整图在本机 CPU 4 线程的解码至后处理耗时中位数 ${d.cpu_ms.median.toFixed(1)} ms，P95 ${d.cpu_ms.p95.toFixed(1)} ms。</p>
   </div>
   <div class="card"><div class="line"><h3>人工抽检能覆盖多少错漏？</h3>
   <div class="controls" id="budgets">${[5,10,20,30,50,100].map(v=>'<button data-pct="'+v+'">'+v+'%</button>').join("")}</div></div>
   <p id="sample" class="hint"></p><div id="bars"></div>
   <p class="hint">只计算整图初筛阶段的误报与漏检。弱候选指分数在 [0.025, 0.25) 的候选框。覆盖代表错漏位于入选图片中，一张图可能包含很多目标。未测量人工耗时或纠正率。按文件名前缀分组重采样，20% 风险排序的覆盖率区间很宽，跨场景需重新验收。</p>
   </div>`;
  function cost(){
    const w=Number($("cost").value),gap=(rand.fn-sel.fn)*w-(sel.fp-rand.fp);
    $("price").textContent=w.toFixed(2);
    $("choice").textContent="按当前假设，"+(gap>0?"优先补扫":"随机补扫")+"的估算损失较低，两者相差约 "+num(Math.abs(gap))+
      " 次误报的代价。临界比值为 "+((sel.fp-rand.fp)/(rand.fn-sel.fn)).toFixed(3)+"。仅按误报和漏检线性计价，未计入人工时长及实际费用。";
  }
  function budget(pct){
    const r=d.curve.find(v=>v.pct===pct);
    $("sample").textContent="抽检 "+num(r.frames)+" 张，按模型风险排序可覆盖 "+num(r.risk*d.review.total_errors/100)+" / "+num(d.review.total_errors)+" 个错漏。";
    $("bars").innerHTML=[["risk","模型风险","#088371"],["weak","弱候选数","#377b9b"],["count","已检框数","#7797a6"],["random","随机期望","#a3b4bc"]].map(([k,t,c])=>
     `<div class="barline"><span>${t}</span><div class="track"><i style="width:${r[k]}%;background:${c}"></i></div><b>${fmt(r[k])}</b></div>`).join("");
    for(const b of $("budgets").children)b.classList.toggle("active",Number(b.dataset.pct)===pct);
  }
  $("cost").oninput=cost;cost();
  for(const b of $("budgets").children)b.onclick=()=>budget(Number(b.dataset.pct));
  budget(20);
}
