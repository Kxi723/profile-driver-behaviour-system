// Local unit test of cloud/worker.js (imported directly) against an in-memory R2 mock.
import worker from '../cloud/worker.js';
class Bucket {
  constructor(){ this.m=new Map(); }
  async get(k){ const v=this.m.get(k); if(v===undefined) return null; return {json:async()=>JSON.parse(v), text:async()=>v}; }
  async head(k){ return this.m.has(k)?{size:this.m.get(k).length}:null; }
  async put(k,v){ this.m.set(k,String(v)); }
  async delete(k){ for(const x of [].concat(k)) this.m.delete(x); }
  async list({prefix}){ return {objects:[...this.m.keys()].filter(k=>k.startsWith(prefix)).map(key=>({key})), truncated:false}; }
  async createMultipartUpload(key){ return {key, uploadId:'u1'}; }
  resumeMultipartUpload(key){ return {uploadPart:async(n)=>({partNumber:n,etag:'e'}), complete:async()=>{this.m.set(key,'video')}, abort:async()=>{}}; }
}
const env={BUCKET:new Bucket(), AUTH_SECRET:'local-test-secret-not-production', ALLOWED_ORIGINS:''};
const B='https://local.test';
async function call(method,path,{token,body,headers={}}={}){
  const h={...headers}; if(token!==undefined) h.Authorization='Bearer '+token;
  if(body!==undefined) h['Content-Type']='application/json';
  const r=await worker.fetch(new Request(B+path,{method,headers:h,body:body===undefined?undefined:(typeof body==='string'?body:JSON.stringify(body))}),env,{});
  const txt=await r.text(); let j; try{j=JSON.parse(txt)}catch{j=txt}
  return {status:r.status, body:j};
}
// two throwaway local accounts (exist only in the in-memory mock)
const A=await call('POST','/api/auth/register',{body:{email:'drivera@local.test',password:'testpass123'}});
const Bb=await call('POST','/api/auth/register',{body:{email:'driverb@local.test',password:'testpass123'}});
const tA=A.body.token, uidB=Bb.body.user.uid;
// B uploads one trip so A has a real target
await env.BUCKET.put(`trips/${uidB}/20261201-090000_trip1.mp4`,'video');
await env.BUCKET.put(`trips/${A.body.user.uid}/20261201-080000_trip1.mp4`,'video');
const tampered = tA.slice(0,-3) + (tA.endsWith('AAA')?'BBB':'AAA');
const rows=[
 ['TC1','GET /api/trips','Missing Bearer token',401,'unauthorized', await call('GET','/api/trips')],
 ['TC2','GET /api/trips','Tampered Bearer token',401,'invalid token', await call('GET','/api/trips',{token:tampered})],
 ['TC3','POST /api/auth/register','Already registered email',409,'An account with this email already exists.', await call('POST','/api/auth/register',{body:{email:'drivera@local.test',password:'anotherpass1'}})],
 ['TC4','POST /api/upload/create','Extension set to mov',400,'ext must be webm or mp4', await call('POST','/api/upload/create',{token:tA,body:{trip:2,stamp:'20261201-100000',ext:'mov'}})],
 ['TC5','POST /api/upload/create','Duplicate timestamp and trip number',409,'already uploaded', await call('POST','/api/upload/create',{token:tA,body:{trip:1,stamp:'20261201-080000',ext:'mp4'}})],
 ['TC6','PUT /api/upload/part',"A's token, B's key",403,'bad key', await call('PUT',`/api/upload/part?key=${encodeURIComponent(`trips/${uidB}/20261201-090000_trip1.mp4`)}&uploadId=u1&partNumber=1`,{token:tA,body:'x',headers:{'Content-Length':'1'}})],
 ['TC7',`DELETE /api/trips/<B stem>`,"A's token",403,'invalid trip stem', await call('DELETE',`/api/trips/trips_${uidB}_20261201-090000_trip1`,{token:tA})],
];
let pass=0;
for(const [tc,req,cond,es,em,res] of rows){
  const ok = res.status===es && res.body && res.body.error===em;
  if(ok) pass++;
  console.log(`${tc} | ${req} | ${cond} | expected ${es} "${em}" | actual ${res.status} "${res.body&&res.body.error}" | ${ok?'Passed':'FAILED'}`);
}
console.log(`B's video still present after TC7: ${await env.BUCKET.head(`trips/${uidB}/20261201-090000_trip1.mp4`)?'yes':'no'}`);
console.log(`passed ${pass} of ${rows.length}`);
