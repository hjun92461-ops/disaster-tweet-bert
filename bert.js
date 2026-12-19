"use strict";
// Float16 on disk, float32 activations and double-precision sums.
let weights = {}, vocab;
function initialize(index, bytes, words) {
  vocab = new Map(words.trim().split(/\r?\n/).map((w,i)=>[w,i]));
  const bits = new Uint16Array(bytes), vals = new Float32Array(bits.length);
  const lut = new Float32Array(65536);
  for (let i=0;i<65536;i++){
    const e=(i>>>10)&31, m=i&1023;
    lut[i]=(i&32768?-1:1)*(e ? (1+m/1024)*2**(e-15) : m*2**-24);
  }
  for (let i=0;i<vals.length;i++) vals[i]=lut[bits[i]];
  for (const [key,[start,size]] of Object.entries(index)) weights[key]=vals.subarray(start,start+size);
  if(vals.length!==11171074 || vocab.size!==30522) throw Error("Incomplete model");
}
function tokenize(s) {
  const entities={amp:"&",gt:">",lt:"<",quot:'"',apos:"'",nbsp:" "};
  s=s.replace(/&(amp|gt|lt|quot|apos|nbsp);/g,(_,k)=>entities[k])
    .replace(/&#(x[\da-f]+|\d+);/gi,(_,n)=>String.fromCodePoint(Math.min(1114111,parseInt(n[0].toLowerCase()==="x"?n.slice(1):n,n[0].toLowerCase()==="x"?16:10))))
    .replace(/https?:\/\/\S+|www\.\S+/gi," ").replace(/(?<![\p{L}\p{N}_])@\w+/gu," ").replace(/#/g,"")
    .replace(/[\t\r\n]/g," ").replace(/[\p{Cc}\p{Cf}\uFFFD]/gu,"")
    .toLowerCase().normalize("NFD").replace(/\p{Mn}/gu,"")
    .replace(/([!-/:-@[-\x60{-~\p{P}\p{Script=Han}])/gu," $1 ").trim();
  if(!s) return [];
  const ids=[101];
  for(const word of s.split(/\s+/)){
    const pieces=[]; let pos=0;
    while(pos<word.length){
      let end=word.length, id;
      if(word.length<=100) for(;end>pos;end--){
        id=vocab.get((pos?"##":"")+word.slice(pos,end));
        if(id!==undefined) break;
      }
      if(id===undefined){pieces.length=0;pieces.push(100);break}
      pieces.push(id);pos=end;
    }
    ids.push(...pieces);
    if(ids.length>=63) break;
  }
  return ids.slice(0,63).concat(102);
}
function linear(x,name){
  const w=weights[name+".weight"], b=weights[name+".bias"], y=new Float32Array(b.length);
  let ix=0;
  for(let j=0;j<b.length;j++){
    let sum=b[j];
    for(let k=0;k<x.length;k++) sum+=w[ix++]*x[k];
    y[j]=sum;
  }
  return y;
}
function norm(x,name,res){
  const w=weights[name+".weight"], b=weights[name+".bias"];
  let mean=0,v=0;
  for(let j=0;j<256;j++){if(res)x[j]+=res[j];mean+=x[j]}
  mean/=256;
  for(let j=0;j<256;j++)v+=(x[j]-mean)**2;
  const scale=1/Math.sqrt(v/256+1e-12);
  for(let j=0;j<256;j++)x[j]=(x[j]-mean)*scale*w[j]+b[j];
  return x;
}
function attention(x,p){
  const project=k=>x.map(a=>linear(a,p+"self."+k));
  const q=project("query"), k=project("key"), v=project("value");
  return x.map((row,i)=>{
    const y=new Float32Array(256), score=new Float64Array(x.length);
    for(let h=0;h<256;h+=64){
      let max=-Infinity,total=0;
      for(let j=0;j<x.length;j++){
        let t=0;
        for(let d=h;d<h+64;d++) t+=q[i][d]*k[j][d];
        score[j]=t/8;max=Math.max(max,score[j]);
      }
      for(let j=0;j<x.length;j++) total+=(score[j]=Math.exp(score[j]-max));
      for(let j=0;j<x.length;j++){
        const a=score[j]/total;
        for(let d=h;d<h+64;d++)y[d]+=a*v[j][d];
      }
    }
    return norm(linear(y,p+"output.dense"),p+"output.LayerNorm",row);
  });
}
function gelu(x){
  const z=Math.abs(x)/Math.SQRT2,t=1/(1+0.3275911*z);
  const erfc=(((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t)*Math.exp(-z*z);
  return x*0.5*(x<0?erfc:2-erfc);
}
function infer(ids) {
  const p="bert.embeddings.", w=weights[p+"word_embeddings.weight"], pos=weights[p+"position_embeddings.weight"], seg=weights[p+"token_type_embeddings.weight"];
  let x=ids.map((id,i)=>{
    const row=new Float32Array(256);
    for(let d=0;d<256;d++)row[d]=w[id*256+d]+pos[i*256+d]+seg[d];
    return norm(row,p+"LayerNorm");
  });
  for(let i=0;i<4;i++){
    const root="bert.encoder.layer."+i+".";
    x=attention(x,root+"attention.").map(row=>{
      const hidden=linear(row,root+"intermediate.dense").map(gelu);
      return norm(linear(hidden,root+"output.dense"),root+"output.LayerNorm",row);
    });
  }
  const [a,b]=linear(linear(x[0],"bert.pooler.dense").map(Math.tanh),"classifier");
  return 1/(1+Math.exp(a-b));
}
if(typeof module!=="undefined") module.exports={initialize,infer,tokenize};
else {
  async function load(){
    const get=async(path,type)=>{const r=await fetch(path);if(!r.ok)throw Error(path);return r[type]()};
    let done=0;
    const [index,words,...parts]=await Promise.all([get("index.json","json"),get("vocab.txt","text"),
      ...[0,1,2,3].map(async n=>{const b=await get("bert-"+n+".bin","arrayBuffer");postMessage({done:++done});return b})]);
    initialize(index,await new Blob(parts).arrayBuffer(),words);
    postMessage({ready:true});
  }
  onmessage=({data})=>{
    try{const ids=tokenize(data.text);postMessage({id:data.id,p:ids.length?infer(ids):null})}
    catch(e){postMessage({id:data.id,error:true})}
  };
  load().catch(()=>postMessage({failed:true}));
}
