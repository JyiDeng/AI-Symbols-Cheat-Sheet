const $=s=>document.querySelector(s), input=$('input'), article=$('article'), aside=$('aside')
const math=s=>'<div class="math">'+katex.renderToString(s,{strict:false})+'</div>'
const sig=x=>1/(1+Math.exp(-x)),soft=x=>Math.log1p(Math.exp(x))
function normal(x){
 let t=1/(1+.2316419*Math.abs(x)),p=.39894228*Math.exp(-x*x/2)*t*(.31938153+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))))
 return x<0?p:1-p
}
const curves={
sq:x=>x*x,abs:Math.abs,huber:x=>Math.abs(x)<1?x*x/2:Math.abs(x)-.5,
prob:x=>-Math.log(x),focal:x=>-((1-x)**2)*Math.log(x),
hinge:x=>Math.max(0,1-x),kl:x=>.7*Math.log(.7/x)+.3*Math.log(.3/(1-x)),
cos:x=>1-Math.cos(x),nce:x=>soft(-5*x),trip:x=>Math.max(0,x+1),dice:x=>1-2*x/(1+x),
relu:x=>Math.max(0,x),leaky:x=>Math.max(.1*x,x),sig,tanh:Math.tanh,gelu:x=>x*normal(x),silu:x=>x*sig(x),elu:x=>x<0?Math.expm1(x):x,soft,mish:x=>x*Math.tanh(soft(x)),
meanSq:x=>(2+x*x)/3,meanAbs:x=>(2+Math.abs(x))/3}
const domains={prob:[.01,1,'概率'],focal:[.01,1,'概率'],kl:[.01,.99,'概率'],dice:[0,1,'前景概率'],cos:[0,Math.PI,'夹角'],nce:[-1,1,'正样本相似度'],hinge:[-3,3,'yz'],trip:[-3,3,'距离差'],meanSq:[-6,6,'第三个残差']}
const fmt=x=>+x.toFixed(3)
function draw(fig){
 let key=fig.dataset.key,lab=key==='meanSq',keys=lab?[key,'meanAbs']:[key]
 let [a,b,name]=domains[key]||[-4,4,['sq','abs','huber'].includes(key)?'残差 e':'输入 x']
 if(en)name=({'概率':'Probability','前景概率':'Foreground probability','夹角':'Angle','正样本相似度':'Positive similarity','距离差':'Distance difference','第三个残差':'Third residual','残差 e':'Residual e','输入 x':'Input x'})[name]||name
 const xs=Array.from({length:401},(_,i)=>a+(b-a)*i/400),ys=xs.map(curves[key])
 let lo=Math.min(0,...ys),hi=Math.max(...ys)
 if(lo<0)lo=Math.min(lo,-hi*.16)
 const X=x=>44+420*(x-a)/(b-a),Y=y=>182-164*(y-lo)/(hi-lo)
 let html='<svg viewBox="0 0 480 213" role="img" aria-label="'+key+' 函数图" font-size="12" fill="#636879">'
 for(let i=0;i<=4;i++){
 let x=a+(b-a)*i/4,y=lo+(hi-lo)*i/4
 html+='<path stroke="#e5e7ef" d="M44 '+Y(y)+'h420 M'+X(x)+' 18v164"/><text text-anchor="end" x="38" y="'+(Y(y)+4)+'">'+(+y.toFixed(2))+'</text><text text-anchor="middle" x="'+X(x)+'" y="202">'+(+x.toFixed(2))+'</text>'
 }
 html+='<path stroke="#9399b0" d="M44 '+Y(0)+'h420 M'+X(Math.max(0,a))+' 18v164"/>'
 keys.forEach((k,i)=>html+='<path fill="none" stroke="'+(i?'#bc5828':'#5266ca')+'" stroke-width="3" d="M'+xs.map(x=>X(x)+','+Y(curves[k](x))).join('L')+'"/>')
 fig.innerHTML=html+'<g/></svg><figcaption></figcaption>'
 let svg=fig.querySelector('svg')
 function mark(x){
 svg.querySelector('g').innerHTML='<path stroke="#8189a5" stroke-dasharray="4 4" d="M'+X(x)+' 18v164"/>'+keys.map((k,i)=>'<circle cx="'+X(x)+'" cy="'+Y(curves[k](x))+'" r="5" stroke="white" fill="'+(i?'#bc5828':'#5266ca')+'"/>').join('')
 fig.lastChild.textContent=name+' = '+fmt(x)+(lab?'':'　 →　'+(Object.keys(curves).indexOf(key)<11?tr('损失','Loss'):tr('输出','Output'))+' = '+fmt(curves[key](x)))
 if(lab)$('#values').innerHTML='<b>MSE　'+fmt(curves.meanSq(x))+'</b>　　 <b>MAE　'+fmt(curves.meanAbs(x))+'</b>'
 }
 if(lab){let slider=$('#slider');slider.oninput=()=>mark(+slider.value);slider.oninput()}
 else {mark((a+b)/2);svg.onpointermove=e=>{let px=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse()).x;mark(a+(b-a)*Math.min(1,Math.max(0,(px-44)/420)))}}
}
const order=[1,2,3,4,5,6,7,0]
let en=false,page=1
try{en=localStorage.getItem('ai-symbols-language')==='en'}catch{}
const tr=(zh,eng)=>en?eng:zh
const all=order.flatMap(i=>chapters[i].items.map((row,j)=>({i,j,terms:[chapters[i].title,translated[i].title,...row.slice(0,5),...translated[i].items[j].slice(1,4)].join(' ').toLowerCase()})))
function setLanguage(){
 document.documentElement.lang=tr('zh-CN','en')
 document.title=tr('科研速查手册','AI Symbols Cheat Sheet')
 $('strong').lastChild.textContent=tr(' 科研速查手册',' AI Cheat Sheet')
 input.placeholder=tr('搜索公式、缩写、符号','Search terms or symbols')
 input.setAttribute('aria-label',tr('搜索','Search'))
 $('#lang').textContent=tr('English','中文')
 $('#count').textContent=tr('手册目录　 /　'+all.length+' 条','Contents / '+all.length+' entries')
 $('nav').innerHTML=order.map((i,pos)=>'<button><em>0'+(pos+1)+'</em>'+tr(chapters,translated)[i].title+'<b>'+chapters[i].items.length+'</b></button>').join('')
 document.querySelectorAll('nav button').forEach((el,pos)=>el.onclick=()=>go(order[pos]))
}
$('#lang').onclick=()=>{en=!en;try{localStorage.setItem('ai-symbols-language',en?'en':'zh')}catch{}setLanguage();render()}
setLanguage()
function go(i){location.hash=i;input.value='';render()}
$('#prev').onclick=()=>go(order[(order.indexOf(page)+order.length-1)%order.length])
$('#next').onclick=()=>go(order[(order.indexOf(page)+1)%order.length])
$('#menu').onclick=()=>aside.classList.toggle('open')
article.onclick=()=>aside.classList.remove('open')
function render(){
 let [n,j]=location.hash.slice(1).split('/');page=n && chapters[+n]?+n:1
 if(page===6&&+j>=5){page=7;j=String(+j-5)}
 let book=tr(chapters,translated),c=book[page],q=input.value.trim().toLowerCase()
 if(document.activeElement!==input)aside.classList.remove('open')
 document.querySelectorAll('nav button').forEach((el,i)=>el.classList.toggle('active',order[i]===page&&!q))
 $('#crumb').textContent=tr('科研手册　 /　','AI Cheat Sheet / ')+(q?tr('搜索结果','Search results'):c.title)
 let rows=all.filter(o=>q?o.terms.includes(q):o.i===page).map(o=>({...o,row:book[o.i].items[o.j]}))
 if(q){
 const exact=rows.filter(o=>o.row[0].toLowerCase()===({'，':',','；':';','竖线':'|'}[q]||q))
 if(exact.length&&['，',',','；',';','|'].includes(q)) rows=exact
 else rows=[...exact,...rows.filter(o=>!exact.includes(o))]
}
let html='<h1>'+(q?tr('找到 '+rows.length+' 条',rows.length+' results'):c.title)+'</h1><p>'+(q?tr('清空搜索框可返回当前章节。','Clear search to return to the chapter.'):c.desc)+'</p>'
 if(page===0&&!q){
 html+='<div class="cards intro">'+c.items.map(([k,t,f,d,en],i)=>'<section id="r'+i+'" class="card"><h2><span class="tag">'+k+'</span>'+t+' <sub>'+en+'</sub></h2>'+math(f)+'<p>'+d+'</p></section>').join('')+'</div>'
 if(en){
 html+='<section class="lab"><div><h2>How much does one outlier matter?</h2><p>Each residual is prediction minus target. Keep the first two residuals at −1 and 1. Drag the slider to change the third.</p><input aria-label="Third residual" id="slider" type="range" min="-6" max="6" step=".1" value="4"><div id="values"></div></div><figure data-key="meanSq"></figure></section>'
 html+='<section class="card"><h2>When do MLE and MSE agree?</h2><p>With independent zero-mean Gaussian residuals of the same fixed variance, negative log likelihood equals a positive multiple of MSE plus a constant. Both objectives select the same optimal parameters. Independent zero-centered Laplace noise with fixed scale gives MAE instead.</p><p>EMA can run separately during training. With previous average 10, observation 20 and β = 0.9, the new average is 11.</p></section>'
 }else{
 html+='<section class="lab"><div><h2>一个离群点会改变多少？</h2><p>残差 eᵢ 等于预测值减去真值。这里样本数 n 为 3，前两个残差固定为 −1 和 1。拖动滑块改变第三个残差。</p><input aria-label="第三个残差" id="slider" type="range" min="-6" max="6" step=".1" value="4"><div id="values"></div></div><figure data-key="meanSq"></figure></section>'
 html+='<section class="card"><h2>什么时候 MLE 会得到和 MSE 一样的解？</h2><p>假设各样本的预测残差独立，服从均值为零、方差相同且固定的高斯分布。负对数似然就等于 MSE 乘以一个正常数再加一个常数。两者选出的最优参数相同。把噪声换成中心为零、尺度固定的独立拉普拉斯噪声，对应的目标就变成 MAE。</p><p>EMA 可以在训练过程中单独使用。例如上次均值是 10，当前观测是 20，β 取 0.9，更新后得到 11。</p></section>'
 }
 }else{
 html+='<div class="cards">'+rows.map(({row:[k,t,f,d,en,key],i,j})=>'<section id="r'+(q?i+'-':'')+j+'" class="card '+(key?'plot':'')+'"><div><h2><span class="tag">'+k+'</span>'+t+'</h2>'+math(f)+'<p>'+d+'</p>'+(q?'<a href="#'+i+'/'+j+'">'+book[i].title+' ↗</a>':'')+'</div>'+(key?'<figure data-key="'+key+'"></figure>':'')+'</section>').join('')+'</div>'
 }
 article.innerHTML=html;document.querySelectorAll('figure').forEach(draw)
 $('#scroll').scrollTop=0
 if(!q&&/^\d+$/.test(j))$('#r'+j)?.scrollIntoView()
}
input.oninput=render
input.onkeydown=e=>{if(e.key==='Enter'){input.blur();aside.classList.remove('open')}}
window.onhashchange=()=>{input.value='';render()}
article.addEventListener('click',e=>{if(e.target.closest('a')?.hash===location.hash&&e.target.closest('a')){input.value='';render()}})
window.onkeydown=e=>{if(e.key==='Escape'){input.value='';input.blur();render()}if(e.key==='/'&&document.activeElement!==input){e.preventDefault();aside.classList.add('open');input.focus()}}
render()

