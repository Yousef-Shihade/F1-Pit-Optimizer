import {readFileSync,writeFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import assert from 'node:assert/strict';
const read = name => readFileSync(new URL('../06_experiments/learning_study/'+name,import.meta.url));
const races={}, seeds=new Set(), stats={};
const selected={fixed:0,rolling_pace:0,standard:48000,dueling:24000};
const rows = data=>data.toString().trim().split(/\r?\n/).slice(1).map(line=>line.split(','));
for(const [family,id,agent,budget,seed,time,actions] of rows(gunzipSync(read('budget_test.csv.gz')))){
  if(selected[agent]!==+budget) continue;
  assert(/^[0-3]{62}$/.test(actions)&&+time>0);
  const race=(races[family]??={})[id]??={};
  if(+seed) seeds.add(seed);
  const stops=[];
  [...actions].forEach((a,i)=>{if(+a) stops.push([i+1,+a])});
  race[agent+seed]=[+time,stops];
}
for(const [family,agent,budget,ref,,mean,lo,hi] of rows(read('budget_effects.csv'))){
  if(ref==='fixed'&&selected[agent]===+budget) (stats[family]??={})[agent]=[+mean,+lo,+hi];
}
assert.equal(seeds.size,6);
assert.equal(Object.keys(races).length,3);
for(const [family,cases] of Object.entries(races)){
  assert.equal(Object.keys(cases).length,1024);
  for(const agent of ['rolling_pace','standard','dueling']){
    let total=0;
    for(const race of Object.values(cases)){
      for(const seed of seeds) total+=race.fixed0[0]-race[agent+(agent==='rolling_pace'?0:seed)][0];
    }
    assert(Math.abs(total/6144-stats[family][agent][0])<1e-6);
  }
}
writeFileSync(new URL('data.js',import.meta.url),'const study='+JSON.stringify({races,seeds:[...seeds].sort(),stats})+';\n');
