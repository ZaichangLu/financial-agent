"use strict";
const $ = id => document.getElementById(id);
const esc = x => String(x ?? "").replace(/[&<>"']/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num = (x,n=3) => x == null ? "—" : x.toFixed(n);
const pct = (x,n=1) => x == null ? "—" : (100*x).toFixed(n)+"%";
const labels = {all:"全部", accepted:"已入库",rejected:"已淘汰",pending:"待复核"};
const refLabels = {matched:"原文指标相符",different:"超出原文容差",unavailable:"无法对照"};
const chip = s => `<span class="chip ${s}">${labels[s]}</span>`;
const metric = (name,value) => `<div><label>${name}</label><b>${value}</b></div>`;
const tag = x => x==null?"":x<0?"negative":"positive";
let state, meta, rows=[], filter="all", view="all", selected, search="", timer, waiting=false;
const isOld = () => meta.history.length && state.id!==meta.history[0].id;
async function api(url,body){
  const options = {headers:{"X-FactorLab":"1"}};
  if (body!=null){
    options.method="POST";
    if(body instanceof FormData) options.body=body;
    else {options.body=JSON.stringify(body);options.headers["Content-Type"]="application/json"}
  }
  const res=await fetch("/api/"+url, options);
  const data=await res.json().catch(()=>({error:"服务响应异常，请查看运行终端"}));
  if(!res.ok || data.error) throw new Error(data.error||"请求失败");
  return data;
}
function toast(text){
  clearTimeout(timer); $("toast").textContent=text; $("toast").hidden=false;
  timer=setTimeout(()=>$("toast").hidden=true,4000);
}
async function load(batch){
  meta=await api("state"+(batch?"?batch="+batch:""));
  state=meta.state;rows=state.rows;
  $("mode").textContent=state.demo?"模拟数据":"本地研究";
  $("mode").className="chip "+(state.demo?"demo":"accepted");
  $("add").textContent=state.demo?"模拟说明":"＋ 导入资料";
  $("add").disabled=!!isOld();$("setup").disabled=!!isOld();
  render();
  chatInit();
}
function empty(title,msg,action=""){
  return `<div class="card empty"><h2>${esc(title)}</h2><p>${esc(msg)}</p>${action}</div>`;
}
function render(){
  const m=state.market, mix=view==="mix";
  document.querySelectorAll("nav button").forEach(b=>b.classList.toggle("active",b.dataset.view===view));
  const msg=m?`${m.start} — ${m.end}　·　${m.days} 个交易日　·　${m.assets} 只证券　·　单边 ${state.config.cost_bps} bp`:"导入论文和行情，即可开始第一批研究";
  $("heading").innerHTML=`<div class="row"><div><h1>${mix?"组合研究":view==="accepted"?"因子库":"因子研究台"}</h1>
    <p class="muted">${isOld()?"历史快照 · ":""}${msg}</p></div><div class="actions">
    ${state.id?`<select id="batch" aria-label="切换批次">${meta.history.map(h=>`<option value="${h.id}" ${h.id===state.id?"selected":""}>批次 ${String(h.id).padStart(3,"0")}${h.id===meta.history[0].id?" · 最新":""}</option>`).join("")}</select>
    <a class="button" href="/api/export/${state.id}${view==="accepted"?"?library=1":""}">↓ 导出${view==="accepted"?"因子库":"报告"}</a>`:""}</div></div>`;
  if ($("batch")) $("batch").onchange=e=>load(e.target.value).catch(err=>toast(err.message));
  if(mix){$("desk").innerHTML=proposal();context();return}
  if(!rows.length){
    $("desk").innerHTML=empty("从一篇论文开始","支持批量导入 PDF、Markdown、TXT 或 JSON。行情表至少需要 date、symbol 和 close 三列。",'<button class="primary" data-action="add">导入论文和行情</button>');
    context();return;
  }
  let stats=view==="all"?`<div class="stats">${Object.keys(labels).map(s=>`<button class="${filter===s?"on":""}" data-filter="${s}"><span><i class="dot ${s}"></i>${labels[s]}</span><strong>${rows.filter(r=>s==="all"||r.status===s).length}</strong></button>`).join("")}</div>`:"";
  $("desk").innerHTML=stats+`<article class="card"><div class="row inset"><h2>${view==="accepted"?"入库因子":"验证结果"} <small>· 留出期</small></h2><input class="search" id="search" type="search" placeholder="搜索论文或因子" aria-label="搜索论文或因子" value="${esc(search)}"></div>
    <div class="scroll" id="list"></div></article><div id="detail"></div>`;
  $("search").oninput=e=>{search=e.target.value;table()};
  table();
}
function table(){
  const visible=rows.filter(r=>(filter==="all"||filter===r.status)&&[r.paper.title,r.claim.name,r.claim.formula].join(" ").toLowerCase().includes(search.trim().toLowerCase()));
  if(!visible.some(r=>r.id===selected))selected=visible[0]?.id;
  $("list").innerHTML=visible.length?`<table><thead><tr><th>因子 / 论文</th><th>Rank IC</th><th>净年化</th><th>夏普</th><th>原文对照</th><th>结论</th></tr></thead>
    <tbody>${visible.map(r=>`<tr data-id="${r.id}" tabindex="0" class="${selected===r.id?"selected":""}"><td><b>${esc(r.claim.name)}</b><small>${esc(r.paper.title)}</small></td>
    <td class="${tag(r.test?.ic)}">${num(r.test?.ic,4)}</td><td class="${tag(r.test?.net_return)}">${pct(r.test?.net_return)}</td><td>${num(r.test?.sharpe,2)}</td>
    <td class="muted">${({matched:"相符",different:"有差异",unavailable:"未对照"})[r.reproduction.status]}</td>
    <td>${chip(r.status)}</td></tr>`).join("")}</tbody></table>`:'<div class="empty">没有符合条件的因子</div>';
  const row=visible.find(r=>r.id===selected);
  $("detail").innerHTML=row?detail(row):"";
  context();
}
function chart(points){
  if(points.length<2)return "";
  const vs=points.map(p=>p.value),lo=Math.min(1,...vs),hi=Math.max(1,...vs);
  const X=i=>48+688*i/(vs.length-1),Y=v=>15+120*(hi-v)/(hi-lo||1);
  const segments=[["train","训练期","#96a6a2"],["validation","验证期","#53749f"],["test","留出期","#088462"]];
  let html=`<svg viewBox="0 0 750 164" class="chart" role="img" aria-label="三个阶段的成本后累计净值曲线">`;
  for(let i=0;i<4;i++){
    const v=hi-(hi-lo)*i/3;
    html+=`<path d="M48 ${Y(v)}H736" stroke="#e8ecea"/><text font-size="11" x="4" y="${Y(v)+4}" fill="#68817a">${v.toFixed(2)}</text>`;
  }
  for(const [key,name,color] of segments){
    const start=points.findIndex(p=>p.split===key);
    if(start<0)continue;
    const end=start+points.filter(p=>p.split===key).length-1;
    const d=vs.slice(Math.max(0,start-1),end+1).map((v,i)=>`${X(Math.max(0,start-1)+i)},${Y(v)}`).join(" ");
    html+=`<polyline points="${d}" stroke="${color}" stroke-width="2" fill="none" stroke-linejoin="round"/><text x="${X(start)}" y="155" font-size="11" fill="${color}">${name} · ${points[start].date.slice(0,7)}</text>`;
  }
  return html+"</svg>";
}
function compareTable(items){
  return `<div class="scroll"><table><thead><tr><th>区间 / 对象</th><th>IC 天数</th><th>Rank IC</th><th>净年化</th><th>夏普</th><th>回撤</th><th>日换手</th></tr></thead><tbody>${items.map(([name,v])=>`<tr><td>${name}</td><td>${v.days}</td><td>${num(v.ic,4)}</td><td>${pct(v.net_return)}</td><td>${num(v.sharpe,2)}</td><td>${pct(v.drawdown)}</td><td>${pct(v.turnover)}</td></tr>`).join("")}</tbody></table></div>`;
}
function detail(r){
  const c=r.claim,t=r.test,ref=r.reproduction;
  const result = ref.reason?esc(ref.reason):`${ref.metric} 原值 ${num(ref.expected,4)}，复算 ${num(ref.actual,4)}，差 ${num(ref.difference,4)}，容差 ${num(ref.tolerance,4)}`;
  return `<article class="card pad"><div class="row"><div class="cluster"><h2>${esc(c.name)}</h2>${chip(r.status)}</div>
    ${isOld()?"":'<button data-action="edit">核对定义</button>'}</div>
    <code>${esc(c.formula)||"尚无公式"}</code>　<small>${c.formula?(c.direction===1?"高值看多":"低值看多"):""}</small>
    <div class="note"><p>${esc(r.reasons.join("。"))}</p><p class="muted">${refLabels[ref.status]} · ${result}</p></div>
    ${t?`<div class="metrics">${metric("留出期 Rank IC",num(t.ic,4))}${metric("校正后 p 值",t.p_adjusted!=null&&t.p_adjusted<.001?"&lt; 0.001":num(t.p_adjusted))}${metric("最大回撤",pct(t.drawdown,2))}${metric("证券覆盖率",pct(t.asset_coverage))}</div>
    ${r.curve.length?'<h3>扣费后累计净值</h3>'+chart(r.curve):""}
    ${compareTable([["训练期",r.train],["验证期",r.validation],["留出期",t]])}`:""}
    <details><summary>论文证据与实验记录</summary><p>${esc(r.paper.title)} · ${esc(c.source||r.paper.name)}</p>
    <p>${esc(c.evidence||"无可用原文摘录")}</p><p>${esc(r.paper.warnings.join("。"))}</p>
    <p class="muted">因子 ${r.id} · 修订 ${r.revision} · 检验次数 ${state.config.trials} · 版本 ${esc(state.version)}</p>
    <p class="muted">原文 SHA-256　${r.paper.hash}<br>行情 SHA-256　${state.market?.hash||"无"}</p></details></article>`;
}
function proposal(){
  const p=state.proposal;
  if(!p.ready)return empty("正在积累验证记录",p.reason||"完成 3 个不同信号的验证，至少 2 个因子入库后，助手会尝试提出组合。");
  const comparison=(title,d)=>`<article class="card pad"><div class="row"><h2>${title}</h2><small>${d.mix.start} — ${d.mix.end}</small></div>
    ${d.delta_ic==null?`<div class="note">${esc([...d.mix.problems,...d.baseline.problems].join("。"))}</div>`:
    `<div class="metrics">${metric("组合 Rank IC",num(d.mix.ic,4))}${metric("IC 差值",num(d.delta_ic,4))}${metric("组合净年化",pct(d.mix.net_return))}${metric("净年化差值",num(100*d.delta_return,1)+" 个百分点")}</div>`}
    ${compareTable([["组合",d.mix],["单因子对照",d.baseline]])}</article>`;
  return `<article class="card pad"><div class="row"><h2>候选组合</h2><span class="chip pending">冻结于 ${p.cutoff}</span></div>
    <div class="mixbar">${p.components.map((c,i)=>`<div>${esc(c.name)} · ${c.direction===1?"正向":"反向"}<strong>${pct(p.weights[i],2)}</strong></div>`).join("")}</div>
    <p>${esc(p.reason)}</p><p class="sub">共比较 ${p.searched} 对，入选组合的平均绝对秩相关为 ${num(p.mean_abs_corr)}。对照因子为${esc(p.components[0].name)}。</p>
    <div class="note">先按方向对每天的因子值做截面排名，再按冻结权重相加。历史验证期参与过成员筛选，只有冻结后新增的日期用于前向检查。候选组合不会直接入库。</div></article>
    ${p.forward?comparison("前向验证",p.forward):empty("等待前向验证","上传保留原历史且含新增交易日的完整 CSV，每个批次只能验证一次。",'<button class="primary" data-action="verify">验证冻结组合</button>')}
    ${comparison("历史验证期 · 仅供研发",p.development)}`;
}

function context(){
  const c=rows.find(r=>r.id===selected);
  $("context").textContent=isOld()?"历史批次只读，请切回最新批次提问":view!=="mix"&&c?"当前因子 · "+c.claim.name:"当前批次 · "+state.id;
}
function bubble(role,text){
  const elem=document.createElement("div");elem.className="bubble "+role;elem.textContent=text;
  $("messages").append(elem);$("messages").scrollTop=$("messages").scrollHeight;
  return elem;
}
function chatInit(){
  $("ai").textContent=meta.llm_chat?"模型问答":"本地问答";
  $("messages").replaceChildren();
  let intro=state.demo?"现在使用隔离的模拟数据。":"";
  intro+=rows.length?`本批次有 ${rows.filter(r=>r.status==="accepted").length} 条因子入库，${rows.filter(r=>r.status==="rejected").length} 条淘汰，${rows.filter(r=>r.status==="pending").length} 条待复核。\n\n选中任意因子，我可以解释它的结论，或为你比较组合表现。`:"请先导入论文和行情。我可以解释数据格式、交易规则和入库条件。";
  bubble("assistant",intro);
  if(!isOld())meta.messages.forEach(m=>bubble(m.role,m.body));
  const questions=rows.length?["为什么这个因子是这个结论？","哪些因子被淘汰了？","推荐一个组合","交易规则是什么？"]:["如何导入论文和行情？","交易规则是什么？"];
  $("suggest").innerHTML=isOld()?"":questions.map(q=>`<button>${q}</button>`).join("");
  $("ask").question.disabled=!!isOld();$("ask").querySelector("button").disabled=!!isOld();
  if(meta.llm_chat)$("ask").question.placeholder="模型将收到问题及实验摘要，请勿输入敏感信息";
}
async function ask(q){
  if(!q||waiting||isOld())return;
  waiting=true;
  $("ask").question.value="";bubble("user",q);const reply=bubble("assistant","正在检查实验记录…");
  try{reply.textContent=(await api("chat",{question:q,selected:view==="mix"?null:selected})).reply}
  catch(e){reply.textContent=e.message}
  finally{waiting=false;$("messages").scrollTop=$("messages").scrollHeight}
}
$("ask").onsubmit=e=>{e.preventDefault();ask(e.target.question.value.trim())};
$("ask").question.onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();$("ask").requestSubmit()}};
$("suggest").onclick=e=>{if(e.target.matches("button"))ask(e.target.textContent)};
$("tabs").onclick=e=>{
  if(e.target.dataset.view){view=e.target.dataset.view;filter=view==="accepted"?"accepted":"all";search="";render()}
};
function modal(title,content,submit,action){
  $("mtitle").textContent=title;
  $("editor").innerHTML=content+'<p class="error" role="alert"></p><button class="primary">'+submit+'</button>';
  $("modal").showModal();
  $("editor").onsubmit=async e=>{
    e.preventDefault();
    if(!action){$("modal").close();return}
    const btn=e.target.querySelector("button.primary");btn.textContent="正在处理…";btn.disabled=true;
    try{
      await action(new FormData(e.target));
      $("modal").close();await load();toast("已更新实验记录");
    }catch(err){e.target.querySelector(".error").textContent=err.message}
    finally{btn.textContent=submit;btn.disabled=false}
  };
}
$("close").onclick=()=>$("modal").close();
const fileInput='<label>历史行情 CSV<input name="data" type="file" accept=".csv"></label>';
function add(){
  if(state.demo){
    modal("模拟研究空间",`<p>样本含 48 只虚构证券、420 个初始交易日，另有 80 日用于组合验证。程序在生成数据时植入了两种可预测信号，并设置随机噪声作为对照。</p>
      <p>实验设置与因子定义都可以修改。模拟数据和真实研究保存在独立目录中。</p><div class="note">使用真实数据时，请在项目目录运行 <code>python -m factorlab serve</code>。同时运行时可加 <code>--port 8766</code>。</div>`,"知道了");
    return;
  }
  modal("导入资料",`<label>论文或因子定义，可多选<input type="file" name="papers" multiple accept=".md,.txt,.pdf,.json"></label>${fileInput}
    <p class="sub">CSV 包含 date、symbol、close 和公式引用的数据列。日期格式为 YYYY-MM-DD。使用截至当日可见的数据。上传新行情会重算当前库全部定义。</p>
    ${meta.llm?'<label class="check"><input type="checkbox" name="model" value="1">允许将非结构化论文文字与字段名发往已配置模型</label>':'<p class="sub">离线读取 JSON 或 factor 定义块。普通论文进入待复核，可手动补公式，或用 --llm 启动并重新导入。</p>'}
    <p class="sub">文件快照仅保存在本机，单次上传合计不超过 256 MiB。</p>`,"导入并验证",async form=>{
      for(const name of ["papers","data"])if(!form.get(name)?.name)form.delete(name);
      if(!form.has("papers")&&!form.has("data"))throw Error("请选择论文或行情文件");
      await api("run",form);view=filter="all";search="";
    });
}
function edit(){
  const r=rows.find(r=>r.id===selected),c=r.claim;
  const input=(name,title)=>`<label>${title}<input name="${name}" value="${esc(c[name])}" required></label>`;
  modal("核对因子定义",`<p class="sub">${esc(r.paper.title)} · ${esc(r.paper.name)}<br>${esc(r.reasons.join("。"))}</p>
    <div class="duo">${input("name","因子名称")}<label>预测方向<select name="direction"><option value="1">高值看多</option><option value="-1" ${c.direction===-1?"selected":""}>低值看多</option></select></label></div>
    ${input("formula","因子公式")}<small>可用字段　${esc(state.market?.fields.join("、")||"等待行情")}</small>
    ${input("source","论文页码 / 公式编号")}${input("evidence","证据摘录")}
    <label>原文指标 JSON，可留空<textarea rows="3" name="target" placeholder='{"metric":"ic","value":0.03,"tolerance":0.01,"start":"2020-01-01","end":"2021-01-01","protocol_matched":false}'>${c.target?esc(JSON.stringify(c.target)):""}</textarea></label>
    <label class="check"><input type="checkbox" required>已核对公式、证据、方向、字段时点及原文对照口径</label>`,"记录修订并重新验证",async f=>{
    const claim=Object.fromEntries(f);claim.direction=Number(claim.direction);claim.target=claim.target.trim()?JSON.parse(claim.target):null;
    await api("edit",{claim,confirmed:true,batch:state.id,id:r.id});filter=view="all";search="";
  });
}
function setup(){
  const cfg=state.requested||state.config;
  const names={cost_bps:"单边交易成本 (bp)",min_assets:"每日最少证券数",min_days:"每段最少有效 IC 天数",min_ic:"最低 Rank IC",alpha:"显著性阈值",min_coverage:"最低覆盖率",trials:"多重检验次数下限"};
  modal("实验设置",`<p class="sub">日频截面 · 60% 训练 / 20% 验证 / 20% 留出。收盘生成信号，下一交易日收盘成交，持有一个交易日。</p>
    <div class="duo">${Object.entries(names).map(([k,n])=>`<label>${n}<input name="${k}" type="number" step="any" required value="${cfg[k]}"></label>`).join("")}</div>
    <small>当前校正次数为 ${state.config.trials}。调整参数会创建新批次并重算全部因子。反复查看同一留出期后，它不再是独立样本。</small>`,"保存并重新验证",async form=>{
    const config=Object.fromEntries(Array.from(form,([k,v])=>[k,Number(v)]));
    const data=new FormData();data.set("config",JSON.stringify(config));await api("run",data);
  });
}
function verify(){
  modal("验证冻结组合",state.demo?"使用另行生成的 80 日模拟行情检查当前组合。":fileInput+'<small>保留旧行情的所有字段、证券和历史数据，只追加新日期。</small>',"开始前向验证",form=>api("verify/"+state.id,form));
}
$("setup").onclick=setup;$("add").onclick=add;
$("desk").onclick=e=>{
  const item=e.target.closest("[data-filter],[data-id],[data-action]");
  if(!item)return;
  const d=item.dataset;
  if(d.filter){filter=d.filter;search="";render()}
  if(d.id){selected=d.id;table()}
  if(d.action)({add,edit,verify})[d.action]();
};
$("desk").onkeydown=e=>{if(e.key==="Enter"&&e.target.dataset.id)e.target.click()};
load().catch(e=>toast(e.message));
