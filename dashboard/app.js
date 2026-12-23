const $=id=>document.getElementById(id);
const names={dueling:'Dueling DDQN · 24k',standard:'Double DQN · 48k',rolling_pace:'Rolling pace',fixed:'Fixed plan'};
const tyres=['','Soft','Medium','Hard'], colors=['','#ff686e','#ffd565','#d8e4ef'];
const signed=x=>(x>0?'+':'')+x.toFixed(2);
const gain=x=>'<b class="'+(x<0?'bad':'good')+'">'+signed(x)+' s</b>';
function clock(seconds){
  const ms=Math.round(seconds*1000);
  return new Date(ms).toISOString().slice(11,23);
}
let entries,timer;
$('legend').innerHTML=tyres.slice(1).map((t,i)=>'<b style="color:'+colors[i+1]+'">● '+t+'</b>').join('');
$('seed').innerHTML=study.seeds.map(s=>'<option>'+s+'</option>').join('');
document.querySelectorAll('.axis span').forEach(el=>el.style.left=(+el.textContent-.5)/62*100+'%');
function drawStats(){
  const stats=study.stats[$('scope').value==='balanced'?'balanced':$('family').value];
  $('means').innerHTML=Object.keys(names).filter(k=>stats[k]).map(k=>{
    const [mean,lo,hi]=stats[k];
    return '<div class="row">'+names[k]+gain(mean)+' <span>['+signed(lo)+', '+signed(hi)+']</span></div>';
  }).join('');
}
function stop(){
  clearInterval(timer);timer=null;$('play').textContent='▶ Play';
}
function draw(){
  stop();
  const index=Math.max(1,Math.min(1024,Math.round(+$('race').value)));
  $('race').value=index;
  const [id,data]=Object.entries(study.races[$('family').value])[index-1];
  entries=Object.keys(names).map(k=>{
    const [seconds,stops]=data[k+(k==='fixed'||k==='rolling_pace'?'0':$('seed').value)];
    return {name:names[k],seconds,stops};
  });
  $('case').textContent='TEST CASE '+id;
  $('lines').innerHTML=entries.map(({name,seconds,stops})=>{
    let start=0,compound=2;
    const bars=[...stops,[62,0]].map(([end,next])=>{
      const n=end-start;
      const bar='<span class="stint" style="background:'+colors[compound]+';width:'+n/62*100+'%" title="'+tyres[compound]+' · L'+(start+1)+'–'+end+'">'+(n>=6?tyres[compound][0]+' · '+n:'')+'</span>';
      start=end;compound=next;return bar;
    }).join('');
    return '<div class="grid"><div><strong>'+name+'</strong><div class="sub"></div></div><div class="track">'+bars+'<div class="cursor"></div></div><span>'+clock(seconds)+'</span></div>';
  }).join('');
  document.querySelectorAll('.track').forEach(el=>el.onclick=e=>{
    stop();$('slider').value=1+Math.floor((e.clientX-el.getBoundingClientRect().left)*62/el.clientWidth);frame();
  });
  $('results').innerHTML=[...entries].sort((a,b)=>a.seconds-b.seconds).map(({name,seconds,stops})=>
    '<div class="row">'+name+'<span>Pit '+stops.map(([l,c])=>'L'+l+' → '+tyres[c][0]).join(', ')+'</span>'+gain(data.fixed0[0]-seconds)+'</div>').join('');
  frame();drawStats();
}
function frame(){
  const lap=+$('slider').value,events=[];
  $('lap').textContent='Lap '+lap+' / 62';
  document.querySelectorAll('.cursor').forEach((el,i)=>{
    el.style.left=(lap-.5)/62*100+'%';
    const {stops,name}=entries[i];
    const [last,c]=stops.filter(([l])=>l<lap).at(-1)||[0,2];
    document.querySelectorAll('.sub')[i].textContent=tyres[c]+' · age '+(lap-last-1)+' at start';
    for(const [l,next] of stops) if(l===lap) events.push(name+' → '+tyres[next]);
  });
  $('event').textContent=events.length?'Pit at lap end  /  '+events.join('  •  '):lap===62?'Chequered flag · Race complete':'All strategies stay out';
  if(lap===62) stop();
}
for(const id of ['family','race','seed']) $(id).onchange=draw;
$('scope').onchange=drawStats;
$('slider').oninput=()=>{stop();frame()};
$('next').onclick=()=>{
  stop();
  const laps=entries.flatMap(e=>e.stops.map(s=>s[0]));
  $('slider').value=Math.min(...laps.filter(l=>l>+$('slider').value),62);
  frame();
};
$('play').onclick=()=>{
  if(timer) return stop();
  if(+$('slider').value===62){$('slider').value=1;frame()}
  $('play').textContent='Ⅱ Pause';
  timer=setInterval(()=>{$('slider').value=+$('slider').value+1;frame()},550);
};
draw();
