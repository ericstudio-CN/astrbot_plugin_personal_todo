const $ = id => document.getElementById(id);
const bridge = window.AstrBotPluginView || window.AstrBotPluginPage;
let data, builtin, selected, busy = false;
const current = () => data.templates.find(t => t.id === selected);
const control = key => $(key === "auto" ? "autoSwitch" : key);
function status(text, error=false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}
async function api(action, extra={}) {
  const reply = await bridge.apiPost("enhancement", {action,...extra});
  const response = reply?.ok === undefined ? reply?.data : reply;
  if (!response?.ok) throw new Error(response?.error || "后台未返回有效结果，请检查插件版本。");
  return response;
}
function ask(message) {
  $("question").textContent = message;
  const box = $("confirm");
  box.returnValue = "no";
  return new Promise(resolve => {
    box.onclose = () => resolve(box.returnValue === "yes");
    box.showModal();
  });
}
function options(id, rows, value) {
  const select = $(id);
  select.replaceChildren(...rows.map(([key,label]) => new Option(label,key)));
  if (value && !rows.some(([k]) => k === value)) select.add(new Option(value+"（不可用）",value));
  select.value = value;
}
function models(list) {
  const rows = list.map(p => [p.id,p.id+" · "+p.model]);
  options("provider",[["","跟随当前会话"],...rows],data.settings.provider);
  options("backup",[["","不使用"],...rows],data.settings.backup);
  options("testModel",[["","使用增强模型"],...rows],$("testModel").value);
}
function cards() {
  const cfg = data.settings;
  const active = data.templates.filter(t => t.enabled).map(t => [t.id,t.name || "未命名"]);
  options("default_id",active,cfg.default_id);
  options("auto_id",[["","请选择"],...active],cfg.auto_id);
  $("auto_id").disabled = cfg.auto_mode !== "template";
  const tests = [["default","跟随默认"],["free","自由增强"],...active];
  options("testMode",tests,tests.some(([k])=> k===$("testMode").value) ? $("testMode").value : "default");
  $("cards").replaceChildren(...data.templates.map(t => {
    const b=document.createElement("button");
    b.classList.toggle("selected",selected===t.id);
    b.textContent=(t.name || "未命名") + (t.id===cfg.default_id?" · 默认模板":"");
    const info=document.createElement("small");
    info.textContent=[t.kind==="builtin"?"内置":"自定义",t.enabled?"启用":"禁用",t.description].filter(Boolean).join(" · ");
    b.append(info);
    b.onclick=()=>edit(t.id);
    return b;
  }));
}
function edit(id) {
  selected=id;
  const t=current();
  for(const key of ["name","description","system"]) $(key).value=t[key];
  $("active").checked=t.enabled;
  $("remove").disabled=id==="general";
  $("restore").hidden=id!=="general";
  $("dates").textContent=t.created?"创建于 "+new Date(t.created).toLocaleString()+"　更新于 "+new Date(t.updated).toLocaleString():"尚未保存";
  cards();
}
function dirty(){status("有未保存的更改");}
function render() {
  for(const [key,val] of Object.entries(data.settings)){
    const el=control(key);
    if(el.type==="checkbox") el.checked=val;
    else el.value=val;
    el.onchange=()=>{
      data.settings[key]=el.type==="checkbox"?el.checked:el.type==="number"?el.valueAsNumber:el.value;
      dirty();
      cards();
    };
  }
  edit(data.templates.some(t=>t.id===selected)?selected:data.settings.default_id);
}
for(const key of ["name","description","system"]) $(key).oninput=()=>{
  current()[key]=$(key).value;
  dirty();
  if(key!=="system") cards();
};
function add(copy) {
  const t=copy?{...current()}:{name:"新模板",description:"",system:"",enabled:true};
  t.id=Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,"0")).join("");
  t.kind="custom";
  t.created=t.updated="";
  const base=t.name.slice(0,32)+(copy?"副本":"");
  t.name=base;
  let i=2;
  while(data.templates.some(x=>x.name===t.name)) t.name=base+i++;
  data.templates.push(t);
  edit(t.id); dirty(); $("name").select();
}
$("new").onclick=()=>add(false);
$("duplicate").onclick=()=>add(true);
$("default").onclick=()=>{
  if(!current().enabled) return status("请先启用此模板。",true);
  data.settings.default_id=selected;
  data.settings.mode="template"; render(); dirty();
};
async function deactivate(remove) {
  const t=current(),cfg=data.settings;
  const next=data.templates.find(x=>x.enabled&&x!==t);
  if(!next){edit(t.id);return status("至少保留一个启用的模板。",true);}
  const used=cfg.default_id===t.id||cfg.auto_id===t.id;
  const msg=(remove?"删除":"禁用")+"「"+t.name+"」？"+(used?"默认或自主绘图引用将改为「"+next.name+"」。":"")+"保存后生效。";
  if(!await ask(msg)) return edit(t.id);
  for(const key of ["default_id","auto_id"]) if(cfg[key]===t.id) cfg[key]=next.id;
  if(remove) data.templates=data.templates.filter(x=>x!==t);
  else t.enabled=false;
  render();dirty();
}
$("remove").onclick=()=>deactivate(true);
$("active").onchange=()=>{
  if(!$("active").checked) return deactivate(false);
  current().enabled=true;cards();dirty();
};
$("restore").onclick=async()=>{
  if(await ask("用内置通用模板覆盖当前名称、描述和正文？")){
    for(const k of ["name","description","system"]) current()[k]=builtin[k];
    edit(selected);dirty();
  }
};
function history(rows){
  $("history").replaceChildren(...rows.map(r=>{
    const d=document.createElement("details"),s=document.createElement("summary"),p=document.createElement("pre");
    s.textContent=[new Date(r.time).toLocaleTimeString(),r.source,r.stage,r.model,r.ms+" ms",r.fallback?"已回退":""].filter(Boolean).join(" · ");
    p.textContent=JSON.stringify(r,null,2); d.append(s,p);return d;
  }));
  if(!rows.length) $("history").textContent="本次加载后还没有诊断记录。";
}
async function run(action){
  if(busy) return;
  busy=true;
  $("save").disabled=true;
  $("main").inert=true;
  status(action==="save"?"正在保存…":"正在请求…");
  try {
    if(action==="save"){
      const r=await api("save",{data});
      data=r.data;render();
      if(!data.settings.details || !data.settings.logging) $("history").replaceChildren();
      status("已保存，立即生效");
    } else if(action==="refresh"||action==="reload"){
      const r=await api("state");models(r.providers);history(r.history);status("已刷新，当前草稿保留");
    } else {
      const connect=action==="connect";
      const type=connect?"default":$("testMode").value;
      const summary=$(connect?"connection":"stats");
      if(!connect) { $("output").value=""; $("variants").replaceChildren(); }
      summary.textContent="正在增强…";
      const {result:r}=await api(action,{data,provider:connect?data.settings.provider:$("testModel").value||data.settings.provider,
        spread:$("spread").value,count:$("count").valueAsNumber,
        mode:["default","free"].includes(type)?type:"template",identifier:type,prompt:$("input").value});
      if(!connect) (r.variants||[]).forEach((v,i)=>{
        const b=document.createElement("button");
        b.textContent="复制第 "+(i+1)+" 份";
        b.onclick=async()=>{try{await navigator.clipboard.writeText(v);status("已复制");}catch{
          const box=$("output"),start=box.value.indexOf(v);box.focus();box.setSelectionRange(start,start+v.length);status("请手动复制选中内容");}};
        $("variants").append(b);
      });
      if(!connect) $("output").value=r.enhanced;
      summary.textContent=[r.error||"成功",r.provider,r.model,r.template,r.ms+" ms",r.first_ms!=null?"首段 "+r.first_ms+" ms":"",r.tokens_per_second!=null?r.tokens_per_second+" tokens/s":"",(r.tokens??"未提供")+" Tokens",r.attempts.length&&r.success?"已用备用模型":""].filter(Boolean).join(" · ");
      status(r.error||"测试完成，草稿未自动保存",!r.success);
    }
  } catch(e){
    status(e.message,true);
    if(["test","connect"].includes(action)) $(action==="test"?"stats":"connection").textContent=e.message;
  } finally {busy=false;$("main").inert=false;$("save").disabled=false;}
}
for(const action of ["save","connect","refresh","reload","run","again"]) $(action).onclick=()=>run(["run","again"].includes(action)?"test":action);
$("copy").onclick=async()=>{
  const box=$("output");
  if(!box.value) return status("请先生成结果。",true);
  try{await navigator.clipboard.writeText(box.value);status("已复制");}
  catch{box.select();status(document.execCommand("copy")?"已复制":"结果已选中，请手动复制。");}
};
try{
  await bridge.ready();
  const state=await api("state");
  data=state.data;builtin=state.builtin;
  $("resetSpread").onclick=()=>{$("spread_system").value=data.settings.spread_system=state.spread_default;dirty();};
  models(state.providers);render();history(state.history);
  $("main").hidden=false;$("save").disabled=false;status("设置已载入");
}catch(e){status("无法加载设置："+e.message,true);}
