(function(){
'use strict';
const T=THREE,BG=0x10171e,COL={A:0x47e0c1,B:0xffac54},FPS=30,N=61,V1=new T.Vector3(),V2=new T.Vector3(),Q1=new T.Quaternion(),Q2=new T.Quaternion();
function cvs(){const c=document.createElement('canvas');c.width=c.height=128;return c;}
function blobTex(){const c=cvs(),g=c.getContext('2d'),r=g.createRadialGradient(64,64,0,64,64,64);r.addColorStop(0,'rgba(0,0,0,.9)');r.addColorStop(.45,'rgba(0,0,0,.42)');r.addColorStop(1,'rgba(0,0,0,0)');g.fillStyle=r;g.fillRect(0,0,128,128);return new T.CanvasTexture(c);}
function tagTex(s,col){const c=cvs(),g=c.getContext('2d');g.fillStyle='rgba(16,23,30,.9)';g.beginPath();g.arc(64,64,54,0,7);g.fill();g.lineWidth=8;g.strokeStyle=col;g.stroke();g.fillStyle='#eef4f8';g.font='bold 64px system-ui,sans-serif';g.textAlign='center';g.textBaseline='middle';g.fillText(s,64,68);const t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;return t;}
function segs(a,c,o){const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(a,3));return new T.LineSegments(g,new T.LineBasicMaterial({color:c,transparent:true,opacity:o,depthWrite:false}));}
function edge(m,c,o){m.add(new T.LineSegments(new T.EdgesGeometry(m.geometry,25),new T.LineBasicMaterial({color:c,transparent:true,opacity:o})));return m;}
function dispose(o){o.traverse(x=>{if(x.geometry)x.geometry.dispose();const m=x.material;if(m)(Array.isArray(m)?m:[m]).forEach(q=>q.dispose());});}
function addTrack(b,tr){if(tr)tr.forEach(r=>{b.expandByPoint(V1.set(r[0],r[1],r[2]));b.expandByPoint(V1.set(r[7],r[8],r[9]));});}
function statBox(o){const p=o.pose;return new T.Box3().setFromCenterAndSize(V1.set(p[0],p[1],p[2]),V2.setScalar(Math.hypot(...o.size)));}

window.createArena=function(host){
const R=new T.WebGLRenderer({antialias:true,alpha:false,powerPreference:'high-performance'});
R.setPixelRatio(Math.min(window.devicePixelRatio||1,2));R.shadowMap.enabled=true;R.shadowMap.type=T.PCFSoftShadowMap;
R.toneMapping=T.ACESFilmicToneMapping;R.toneMappingExposure=1.15;R.outputColorSpace=T.SRGBColorSpace;
const cv=R.domElement;cv.style.cssText='display:block;width:100%;height:100%;touch-action:none;cursor:grab';host.appendChild(cv);
const cam=new T.PerspectiveCamera(34,1,.01,100);cam.up.set(0,0,1);
const SH={blob:blobTex(),A:tagTex('A','#47e0c1'),B:tagTex('B','#ffac54')};
const st={az:-2.1,el:.55,dist:2,R:1,tgt:new T.Vector3(),t:0,sid:null,fit:new T.Box3()};
let raf=0,drag=null;
function mkPane(){const s=new T.Scene();s.background=new T.Color(BG);s.add(new T.HemisphereLight(0xcfe3f2,0x141c23,.9));
 const k=new T.DirectionalLight(0xfff4e8,2.3);k.castShadow=true;k.shadow.mapSize.set(2048,2048);k.shadow.bias=-.0003;k.shadow.normalBias=.012;s.add(k,k.target);
 const f=new T.DirectionalLight(0x9cc4ff,.6);s.add(f,f.target);return{s,k,f,g:null,bodies:[],tr:null,arrow:null,u:1};}
const panes=[mkPane(),mkPane()];

function body(o,col){const s=o.size,mat=new T.MeshStandardMaterial({color:col,roughness:.36,metalness:.12}),dk=new T.MeshStandardMaterial({color:0x0e1820,roughness:.5,metalness:.25}),mk=[];let geo,rf,br;
 if(o.shape==='sphere'){const r=s[0]/2;geo=new T.SphereGeometry(r,48,32);const t=new T.TorusGeometry(r*1.004,r*.05,10,64);mk.push(t,t.clone().rotateX(Math.PI/2));rf=r;br=r;}
 else if(o.shape==='cylinder'){const r=s[0]/2,hz=s[2]/2;geo=new T.CylinderGeometry(r,r,s[2],48).rotateX(Math.PI/2);mk.push(new T.BoxGeometry(r*2.02,r*.24,s[2]*1.01));
  [-1,1].forEach(q=>mk.push(new T.TorusGeometry(r*1.003,Math.min(r,hz)*.045,8,64).translate(0,0,q*hz*.78)));rf=Math.max(r,hz)*.9;br=Math.hypot(r,hz);}
 else{geo=new T.BoxGeometry(s[0],s[1],s[2]);mk.push(new T.BoxGeometry(s[0]*1.01,Math.min(s[0],s[1])*.18,s[2]*1.01));rf=Math.hypot(s[0],s[1])*.42;br=Math.hypot(...s)/2;}
 const m=new T.Mesh(geo,mat);m.castShadow=m.receiveShadow=true;edge(m,0xffffff,.3);
 mk.forEach(g=>{const x=new T.Mesh(g,dk);x.castShadow=true;m.add(x);});return{m,rf,br};}

function build(P,sc,tr,bd,lc,lr,fmax,act){
 if(P.g){P.s.remove(P.g);dispose(P.g);}const g=P.g=new T.Group();P.s.add(g);P.tr=tr;P.bodies=[];P.arrow=null;
 const[x0,y0,x1,y1]=bd,w=x1-x0,h=y1-y0,u=P.u=Math.max(w,h),z=.0006;
 const fl=new T.Mesh(new T.PlaneGeometry(80,80),new T.MeshStandardMaterial({color:0x111a21,roughness:1}));fl.position.z=-.03;fl.receiveShadow=true;g.add(fl);
 const bo=new T.Mesh(new T.BoxGeometry(w,h,.03),new T.MeshStandardMaterial({color:0x253541,roughness:.8,metalness:.06}));bo.position.set((x0+x1)/2,(y0+y1)/2,-.015);bo.receiveShadow=true;g.add(edge(bo,0x6d879b,.75));
 const mi=[],ma=[],tk=[];
 for(let i=Math.ceil(x0*10-1e-6);i<=Math.floor(x1*10+1e-6);i++){const x=i/10;(i%5?mi:ma).push(x,y0,z,x,y1,z);}
 for(let i=Math.ceil(y0*10-1e-6);i<=Math.floor(y1*10+1e-6);i++){const y=i/10;(i%5?mi:ma).push(x0,y,z,x1,y,z);}
 const L=i=>i%10?(i%2?.012:.025):.05;
 for(let i=Math.ceil(x0*20-1e-6);i<=Math.floor(x1*20+1e-6);i++){const x=i/20;tk.push(x,y0,z,x,y0+L(i),z);}
 for(let i=Math.ceil(y0*20-1e-6);i<=Math.floor(y1*20+1e-6);i++){const y=i/20;tk.push(x0,y,z,x0+L(i),y,z);}
 g.add(segs(mi,0x3a5163,.45),segs(ma,0x56708a,.7),segs(tk,0xb8cad8,.9));
 if(x0<0&&x1>0&&y0<0&&y1>0)g.add(segs([0,0,.001,.1,0,.001],0xff7a7a,.9),segs([0,0,.001,0,.1,.001],0x7fe3a0,.9));
 (sc.static||[]).forEach(o=>{const m=new T.Mesh(new T.BoxGeometry(...o.size),new T.MeshStandardMaterial({color:0x3e5365,roughness:.48,metalness:.38})),p=o.pose;
  m.position.set(p[0],p[1],p[2]);m.quaternion.set(p[4],p[5],p[6],p[3]).normalize();m.castShadow=m.receiveShadow=true;g.add(edge(m,0xa4bccd,.6));});
 sc.objects.forEach((o,k)=>{const col=COL[o.name]||(k?COL.B:COL.A),b=body(o,col),oo=k*7;g.add(b.m);
  const bl=new T.Mesh(new T.PlaneGeometry(1,1),new T.MeshBasicMaterial({map:SH.blob,transparent:true,depthWrite:false,opacity:.6}));bl.renderOrder=1;g.add(bl);
  const tg=new T.Sprite(new T.SpriteMaterial({map:SH[o.name]||SH.A,depthTest:false,transparent:true}));tg.scale.setScalar(u*.032);tg.renderOrder=10;g.add(tg);
  const pts=[];tr.forEach(r=>pts.push(r[oo],r[oo+1],r[oo+2]));const fg=new T.BufferGeometry();fg.setAttribute('position',new T.Float32BufferAttribute(pts,3));
  const full=new T.Line(fg,new T.LineDashedMaterial({color:col,dashSize:u*.012,gapSize:u*.009,transparent:true,opacity:.5}));full.computeLineDistances();g.add(full);
  const pg=new T.BufferGeometry(),pa=new T.BufferAttribute(new Float32Array((N+1)*3),3);pg.setAttribute('position',pa);
  const pl=new T.Line(pg,new T.LineBasicMaterial({color:col}));pl.frustumCulled=false;g.add(pl);
  const e=tr[N-1],ex=e[oo],ey=e[oo+1],ez=e[oo+2],ring=new T.Mesh(new T.RingGeometry(b.rf*.95,b.rf*1.12,48),new T.MeshBasicMaterial({color:col,transparent:true,opacity:.85,depthWrite:false}));
  ring.position.set(ex,ey,.0015);g.add(ring,segs([ex,ey,.0015,ex,ey,ez],col,.4));
  const dot=new T.Mesh(new T.SphereGeometry(u*.004,12,8),new T.MeshBasicMaterial({color:col}));dot.position.set(ex,ey,ez);g.add(dot);
  if(k===0&&act&&act.vector){const v=new T.Vector3(...act.vector);if(v.lengthSq()>0){v.normalize();const al=u*(.06+.1*(act.force/fmax)),am=new T.MeshStandardMaterial({color:0xeef4f8,roughness:.3,metalness:.4,emissive:0x1d2a36,transparent:true}),ag=new T.Group();
   const sh=new T.Mesh(new T.CylinderGeometry(al*.035,al*.035,al*.72,16),am);sh.position.y=al*.36;const cn=new T.Mesh(new T.ConeGeometry(al*.1,al*.28,24),am);cn.position.y=al*.86;sh.castShadow=cn.castShadow=true;ag.add(sh,cn);
   ag.quaternion.setFromUnitVectors(V2.set(0,1,0),v);ag.position.set(pts[0],pts[1],pts[2]).addScaledVector(v,-(al+b.rf*1.15));g.add(ag);P.arrow=am;}}
  P.bodies.push({m:b.m,rf:b.rf,br:b.br,bl,tg,pl,pa,oo,z0:pts[2]});});
 const k=P.k,sc2=k.shadow.camera;k.position.copy(lc).add(V1.set(-.45,-.75,1.25).normalize().multiplyScalar(lr*4));k.target.position.copy(lc);
 sc2.left=sc2.bottom=-lr*1.15;sc2.right=sc2.top=lr*1.15;sc2.near=lr*.3;sc2.far=lr*9;sc2.updateProjectionMatrix();
 P.f.position.copy(lc).add(V1.set(.9,.7,.6).multiplyScalar(lr*3));P.f.target.position.copy(lc);}

function pose(P,t){const tr=P.tr;if(!tr)return;const f=Math.min(Math.max(t*FPS,0),N-1),i=Math.floor(f),j=Math.min(i+1,N-1),a=f-i,r0=tr[i],r1=tr[j];
 P.bodies.forEach(b=>{const o=b.oo,p=b.m.position,ar=b.pa.array;
  p.lerpVectors(V1.set(r0[o],r0[o+1],r0[o+2]),V2.set(r1[o],r1[o+1],r1[o+2]),a);
  Q1.set(r0[o+4],r0[o+5],r0[o+6],r0[o+3]).normalize();Q2.set(r1[o+4],r1[o+5],r1[o+6],r1[o+3]).normalize();b.m.quaternion.slerpQuaternions(Q1,Q2,a);
  for(let n=0;n<=i;n++){ar[n*3]=tr[n][o];ar[n*3+1]=tr[n][o+1];ar[n*3+2]=tr[n][o+2];}
  ar[i*3+3]=p.x;ar[i*3+4]=p.y;ar[i*3+5]=p.z;b.pa.needsUpdate=true;b.pl.geometry.setDrawRange(0,i+2);
  const hg=Math.max(0,p.z-b.z0),fd=Math.max(0,1-hg/(b.rf*3+.05));b.bl.position.set(p.x,p.y,.0012);b.bl.scale.setScalar(b.rf*2.8*(1+hg*2));b.bl.material.opacity=.62*fd;
  b.tg.position.set(p.x,p.y,p.z+b.br+P.u*.03);});
 if(P.arrow)P.arrow.opacity=t<=.1?.95:.3;}

function place(){const ce=Math.cos(st.el),d=st.dist;cam.position.set(st.tgt.x+d*ce*Math.cos(st.az),st.tgt.y+d*ce*Math.sin(st.az),st.tgt.z+d*Math.sin(st.el));cam.near=d*.01;cam.far=d*30;cam.lookAt(st.tgt);cam.updateProjectionMatrix();}
function fit(){if(st.fit.isEmpty())return;const s=st.fit.getBoundingSphere(new T.Sphere()),vf=T.MathUtils.degToRad(cam.fov),hf=2*Math.atan(Math.tan(vf/2)*cam.aspect);
 st.R=Math.max(s.radius,.1);st.tgt.copy(s.center);st.dist=st.R/Math.sin(Math.min(vf,hf)/2)*1.02;place();}
function req(){if(!raf)raf=requestAnimationFrame(draw);}
function dims(){const w=host.clientWidth,h=host.clientHeight;return[w,h,Math.floor((w-2)/2)];}
function draw(){raf=0;const[w,h,hw]=dims();if(!w||!h||hw<1)return;
 R.setScissorTest(false);R.setClearColor(0x070b0f,1);R.clear();R.setScissorTest(true);
 [[0,panes[0]],[w-hw,panes[1]]].forEach(([x,P])=>{R.setViewport(x,0,hw,h);R.setScissor(x,0,hw,h);R.render(P.s,cam);});}

cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};cv.setPointerCapture(e.pointerId);cv.style.cursor='grabbing';});
cv.addEventListener('pointermove',e=>{if(!drag)return;st.az-=(e.clientX-drag.x)*.008;st.el=Math.min(1.5695,Math.max(.02,st.el+(e.clientY-drag.y)*.008));drag.x=e.clientX;drag.y=e.clientY;place();req();});
const up=()=>{drag=null;cv.style.cursor='grab';};cv.addEventListener('pointerup',up);cv.addEventListener('pointercancel',up);
cv.addEventListener('wheel',e=>{e.preventDefault();st.dist=Math.min(st.R*12,Math.max(st.R*.15,st.dist*Math.exp(e.deltaY*.0012)));place();req();},{passive:false});

const api={
 load(sc,act,mode){if(!sc||!act||!act.real)return;const pt=(mode==='prior'?act.prior:act.pred)||act.pred||act.real,rt=act.real,all=new T.Box3(),cur=new T.Box3();
  (sc.actions||[act]).forEach(a=>['real','pred','prior'].forEach(k=>addTrack(all,a[k])));addTrack(cur,pt);addTrack(cur,rt);
  let ro=0;sc.objects.forEach(o=>ro=Math.max(ro,Math.hypot(...o.size)/2));
  (sc.static||[]).forEach(o=>{const b=statBox(o);all.union(b);cur.union(b);});
  cur.expandByScalar(ro);const pad=Math.max(.15,ro*2);all.expandByScalar(pad);
  const bd=[Math.floor(all.min.x*10)/10,Math.floor(all.min.y*10)/10,Math.ceil(all.max.x*10)/10,Math.ceil(all.max.y*10)/10];
  const lc=new T.Vector3((bd[0]+bd[2])/2,(bd[1]+bd[3])/2,0),lr=Math.hypot(bd[2]-bd[0],bd[3]-bd[1])/2;
  let fmax=1e-6;(sc.actions||[act]).forEach(a=>fmax=Math.max(fmax,a.force||0));
  build(panes[0],sc,pt,bd,lc,lr,fmax,act);build(panes[1],sc,rt,bd,lc,lr,fmax,act);
  st.fit.copy(cur);if(sc.id!==st.sid){st.sid=sc.id;const[,h,hw]=dims();if(h&&hw)cam.aspect=hw/h;fit();}
  panes.forEach(P=>pose(P,st.t));req();},
 seek(t){st.t=+t||0;panes.forEach(P=>pose(P,st.t));req();},
 view(n){if(n==='top'){st.az=-Math.PI/2;st.el=1.5695;}else if(n==='side'){st.az=-Math.PI/2;st.el=.03;}else{st.az=-2.1;st.el=.55;if(n==='reset')fit();}
  place();req();if(typeof window.onArenaViewChange==='function')window.onArenaViewChange(n);},
 resize(){const[w,h,hw]=dims();if(!w||!h)return;R.setPixelRatio(Math.min(window.devicePixelRatio||1,2));R.setSize(w,h,false);cam.aspect=hw/h;place();req();},
 dispose(){ro.disconnect();if(raf)cancelAnimationFrame(raf);panes.forEach(P=>P.g&&dispose(P.g));Object.values(SH).forEach(t=>t.dispose());R.dispose();cv.remove();}};
const ro=new ResizeObserver(()=>api.resize());ro.observe(host);
place();api.resize();return api;};
})();
