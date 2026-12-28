'use strict';
// Interpolate the measured reference lap, scaling its duration to RaceEnv.
const pathData='M'+circuit.map(([,x,y])=>x+' '+y).join('L')+'Z';
for(const line of document.querySelectorAll('.map path.course')) line.setAttribute('d',pathData);
function position(fraction){
  let low=0,high=circuit.length-1;
  while(high-low>1){
    const mid=(low+high)>>1;
    if(circuit[mid][0]<=fraction) low=mid;
    else high=mid;
  }
  const [a,x,y]=circuit[low], [b,u,v]=circuit[high];
  const t=(fraction-a)/(b-a);
  const angle=Math.atan2(v-y,u-x)*180/Math.PI;
  return 'translate('+(x+t*(u-x))+' '+(y+t*(v-y))+') rotate('+angle+')';
}
$('finish').setAttribute('transform',position(0));
let config, current, completed, seconds, stops, active, version=0, tickId, previous;
const offline=location.protocol==='file:';
function flag(text,color='#69efbc'){
  $('flag').textContent='● '+text;
  $('flag').style.color=color;
}
function pause(){
  active=false;
  version++;
  cancelAnimationFrame(tickId);
  $('start').textContent=completed===62?'Race complete':config?'▶ Resume':'▶ Start race';
  $('start').disabled=offline||completed===62;
}
function resetRace(){
  config=current=null;
  stops=completed=seconds=0;
  pause();
  for(const k of ['family','seed','kind']) $(k).disabled=false;
  $('seed').disabled=$('kind').value==='fixed';
  $('car').setAttribute('transform',position(0));
  $('elapsed').textContent=clock(0);
  $('distance').value=0;
  $('laps').replaceChildren();
  $('liveLap').textContent='1 / 62';
  $('age').textContent='0 laps';
  $('compound').textContent='Medium';
  $('compound').style.color=colors[2];
  $('decision').textContent='Ready to race';
  $('last').textContent='—';
  $('runId').textContent='RaceEnv / Singapore';
  $('count').textContent='0';
  $('notice').textContent=offline?'For live simulation, run Start.cmd in the dashboard folder. Study replay works offline.':'';
  flag('READY');
}
function tabMode(live){
  stop();
  if(!live) pause();
  $('live').hidden=$('driver').hidden=!live;
  $('replay').hidden=$('raceLabel').hidden=live;
  $('showLive').setAttribute('aria-pressed',String(live));
  $('showReplay').setAttribute('aria-pressed',String(!live));
  for(const k of ['family','seed','kind']) $(k).disabled=live&&!!config;
  if(live&&config){
    for(const k of ['family','seed','kind']) $(k).value=config[k];
  }
  if(live&&$('kind').value==='fixed') $('seed').disabled=true;
  if(!live) draw();
}
const choice=r=>r.action?'Pit → '+tyres[r.action]:'Stay out';
async function requestLap(){
  const token=version;
  try{
    const response=await fetch('/lap',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({...config,lap:completed+1}),signal:AbortSignal.timeout(10000)});
    if(!response.ok) throw Error(response.status);
    const lap=await response.json();
    if(token!==version) return;
    current=lap;
    seconds=0;
    $('liveLap').textContent=lap.lap+' / 62';
    $('age').textContent=lap.age+(lap.age===1?' lap':' laps');
    $('compound').textContent=tyres[lap.tyre];
    $('compound').style.color=colors[lap.tyre];
    $('decision').textContent=choice(lap);
    flag({GREEN:'GREEN FLAG',SC:'SAFETY CAR',VSC:'VIRTUAL SAFETY CAR'}[lap.phase],
         lap.phase==='GREEN'?'#69efbc':'#ffd565');
    previous=performance.now();
    tickId=requestAnimationFrame(tick);
  }catch(error){
    if(token!==version) return;
    pause();
    $('notice').textContent='No lap received. Check the local server and press Resume.';
  }
}
function tick(now){
  if(!active) return;
  const r=current, duration=r.running+r.pit;
  seconds=Math.min(duration,seconds+Math.max(0,now-previous)*Number($('speed').value)/1000);
  previous=now;
  const fraction=Math.min(1,seconds/r.running);
  $('distance').value=completed+fraction;
  $('elapsed').textContent=clock(r.elapsed-duration+seconds);
  $('car').setAttribute('transform',position(fraction));
  if(seconds<duration){
    if(fraction===1) $('decision').textContent='Pit stop · '+(duration-seconds).toFixed(1)+' s left';
    tickId=requestAnimationFrame(tick);
    return;
  }
  completed++;
  if(r.action) stops++;
  $('count').textContent=stops;
  $('last').textContent=duration.toFixed(3)+' s';
  const row=$('laps').insertRow(0);
  for(const value of [completed,r.phase,tyres[r.tyre],choice(r),r.running.toFixed(3),r.pit.toFixed(3),duration.toFixed(3)])
    row.insertCell().textContent=value;
  current=null;
  if(r.done){
    pause();
    flag('FINISHED');
    $('decision').textContent='Finish · '+clock(r.elapsed);
  }else requestLap();
}
$('start').onclick=()=>{
  if(active) return pause();
  if(!config){
    config={family:$('family').value,seed:+$('seed').value,kind:$('kind').value,
      replicate:Math.floor(Math.random()*1000000)};
    $('runId').textContent='Scenario #'+config.replicate;
    for(const k of ['family','seed','kind']) $(k).disabled=true;
  }
  $('notice').textContent='';
  active=true;
  $('start').textContent='Ⅱ Pause';
  if(!current) return requestLap();
  previous=performance.now();
  tickId=requestAnimationFrame(tick);
};
$('reset').onclick=resetRace;
$('kind').onchange=()=>{$('seed').disabled=$('kind').value==='fixed'};
$('showLive').onclick=()=>tabMode(true);
$('showReplay').onclick=()=>tabMode(false);
document.addEventListener('visibilitychange',()=>{if(document.hidden&&active) pause()});
resetRace();
tabMode(!offline);
