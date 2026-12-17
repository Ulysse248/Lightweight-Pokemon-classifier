const $ = selector => document.querySelector(selector);
const drop = $('#drop'), input = $('input'), img = $('img');
const msg = $('#status'), badge = $('header small');
let seq = 0, species = [], session;

const local = document.documentElement.hasAttribute('data-pytorch');
let selectedFile;
async function initialize() {
  if (local) {
    species = await (await fetch('./tiles.json')).json();
    badge.textContent = '● PyTorch';
    return;
  }
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('vendor/', document.baseURI).href;
  const [model, labels] = await Promise.all([
    ort.InferenceSession.create('./model.onnx', {executionProviders: ['wasm']}),
    fetch('./tiles.json').then(response => response.json())
  ]);
  if (model.outputMetadata[0].shape[1] !== labels.length) throw Error('Label mismatch');
  species = labels;
  session = model;
  badge.textContent = '● Ready';
}

function preprocess(source) {
  const size = session.inputMetadata[0].shape[2];
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = 'white';
  ctx.fillRect(0, 0, size, size);
  const [x, y, w, h] = region();
  const scale = size / Math.max(w, h);
  const width = Math.max(1, Math.round(w * scale));
  const height = Math.max(1, Math.round(h * scale));
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, x, y, w, h, Math.round((size-width)/2), Math.round((size-height)/2), width, height);
  const pixels = ctx.getImageData(0, 0, size, size).data;
  const plane = size * size, values = new Float32Array(3 * plane);
  const mean = [.485, .456, .406], std = [.229, .224, .225];
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < plane; i++) {
      values[c * plane + i] = (pixels[4*i+c] / 255 - mean[c]) / std[c];
    }
  }
  return new ort.Tensor('float32', values, [1, 3, size, size]);
}

function rank(logits) {
  const max = Math.max(...logits);
  const weights = Array.from(logits, value => Math.exp(value - max));
  const sum = weights.reduce((a,b) => a+b, 0);
  return weights.map((weight, i) => [species[i], weight/sum])
    .sort((a,b) => b[1] - a[1]).slice(0, 5);
}

const ready = initialize().catch(error => {
  console.error(error);
  badge.textContent = 'Unavailable';
  msg.textContent = 'Could not load the model. Check your connection and refresh in a modern browser.';
});
function render(data){
 $('output').textContent=data?data.ms.toFixed(2)+' ms':'— ms';
 $('#rows').replaceChildren();
 for(let i=0;i<5;i++){
 const [label,p]=data?.predictions[i]??['—',0],row=document.createElement('div');
 row.className='row';row.innerHTML='<div class="thumb" aria-hidden="true"></div><div><div class="line"><span></span><b></b></div><div class="track"><div></div></div></div>';
 const index=species.indexOf(label);
 if(index>=0){
   const thumb=row.querySelector('.thumb');
   thumb.classList.add('ready');
   thumb.style.backgroundPosition=(index%32*100/31)+'% '+(Math.floor(index/32)*100/31)+'%';
 }
 row.querySelector('span').textContent=label.replace(/^\d+_/,'').replaceAll('_',' ');
 row.querySelector('b').textContent=data?(p<.00005?'<0.01%':(100*p).toFixed(2)+'%'):'—';
 row.querySelector('.track div').style.width=100*p+'%';$('#rows').append(row);
 }}
render();

const editor = $('#editor'), photo = $('#photo'), stage = $('#stage');
const box = $('#box'), identify = $('#identify'), reset = $('#reset');
let crop = null, drag = null;

function step(n) {
  [drop, editor, $('#summary')].forEach((el,i) => el.hidden = i !== n);
  $('section').hidden = n !== 2;
  $('article').classList.toggle('results', n === 2);
  document.querySelectorAll('#steps span').forEach((el,i) => {
    if (i === n) el.setAttribute('aria-current','step');
    else el.removeAttribute('aria-current');
  });
  if (n === 1) {
    fit();
    $('#editor h2').focus({preventScroll:true});
  }
}

$('#edit').onclick = () => { clearResults(); step(1); };
$('#another').onclick = () => {
  clearResults();
  selectedFile = null;
  URL.revokeObjectURL(img.src);
  img.removeAttribute('src');
  step(0);
  drop.focus();
};

// Store edges as fractions of the original, independent of screen size.
function region() {
  const w = img.naturalWidth, h = img.naturalHeight;
  if (!crop) return [0, 0, w, h];
  const x = Math.floor(crop.l*w), y = Math.floor(crop.t*h);
  return [x, y, Math.ceil(crop.r*w)-x, Math.ceil(crop.b*h)-y];
}

function fit() {
  if (editor.hidden || !img.naturalWidth) return;
  const scale = Math.min(stage.clientWidth/img.naturalWidth, stage.clientHeight/img.naturalHeight);
  photo.style.width = img.naturalWidth*scale+'px';
  photo.style.height = img.naturalHeight*scale+'px';
}
new ResizeObserver(fit).observe(stage);

function update(next) {
  crop = next;
  box.hidden = !crop;
  reset.disabled = !crop;
  identify.textContent = crop ? 'Identify crop' : 'Use full image';
  $('#hint').textContent = crop
    ? 'Move the box or drag a corner to resize.'
    : 'Drag a box around one Pokémon, or use the full image.';
  if (!crop) return;
  Object.assign(box.style, {
    left: crop.l*100+'%', top: crop.t*100+'%',
    width: (crop.r-crop.l)*100+'%', height: (crop.b-crop.t)*100+'%'
  });
}

function clearResults() {
  ++seq;
  render();
  identify.disabled = false;
  msg.textContent = 'Images stay on this device.';
}

const clamp = (v, max=1) => Math.max(0, Math.min(v, max));
function point(e) {
  const r = photo.getBoundingClientRect();
  return [clamp((e.clientX-r.left)/r.width), clamp((e.clientY-r.top)/r.height)];
}
photo.onpointerdown = e => {
  if (drag || e.button !== 0) return;
  photo.setPointerCapture(e.pointerId);
  const [x,y] = point(e);
  drag = {id:e.pointerId, x, y, before:crop, move:e.target===box, edge:e.target.dataset.edge};
};
photo.onpointermove = e => {
  if (!drag || drag.id !== e.pointerId) return;
  const [x,y] = point(e);
  const {before, edge, move} = drag;
  let next;
  if (move) {
    const w=before.r-before.l, h=before.b-before.t;
    const l=clamp(before.l+x-drag.x,1-w), t=clamp(before.t+y-drag.y,1-h);
    next={l,t,r:l+w,b:t+h};
  } else {
    const ax = edge ? (edge.endsWith('w') ? before.r : before.l) : drag.x;
    const ay = edge ? (edge.startsWith('n') ? before.b : before.t) : drag.y;
    if (Math.abs(x-ax)*photo.clientWidth < 18 || Math.abs(y-ay)*photo.clientHeight < 18) return;
    next={l:Math.min(x,ax),t:Math.min(y,ay),r:Math.max(x,ax),b:Math.max(y,ay)};
  }
  if (!drag.changed) clearResults();
  drag.changed = true;
  update(next);
};
photo.onlostpointercapture = e => {
  if (drag?.id === e.pointerId) drag = null;
};
photo.onpointercancel = e => {
  if (drag?.id === e.pointerId) update(drag.before);
};
reset.onclick = () => { clearResults(); update(null); };
$('#replace').onclick = () => input.click();

async function run(file) {
  if (!file) return;
  if (!['image/jpeg','image/png','image/webp'].includes(file.type) || file.size > 20*1024**2) {
    msg.textContent = 'Choose a JPG, PNG or WebP up to 20 MB.';
    return;
  }
  clearResults();
  const id = seq;
  drag = null;
  step(0);
  if (img.src) URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(file);
  try {
    await img.decode();
    if (id !== seq) return;
    if (img.naturalWidth * img.naturalHeight > 32000000) {
      msg.textContent = 'Choose an image under 32 megapixels.';
      return;
    }
    selectedFile = file;
    update(null);
    step(1);
  } catch {
    if (id === seq) msg.textContent = 'Could not open this image. Try another file.';
  }
}

async function classify() {
  if (local) {
    const res = await fetch('/predict', {
      method:'POST', body:selectedFile,
      headers:{'X-Local':'1', 'X-Crop':region().join(',')}
    });
    if (!res.ok) throw Error('Local inference failed');
    return res.json();
  }
  if (!session) throw Error('Model unavailable');
  const image = preprocess(img);
  const start = performance.now();
  const {logits} = await session.run({image});
  const ms = performance.now() - start;
  return {ms, predictions: rank(logits.data)};
}

identify.onclick = async () => {
  if (editor.hidden || !selectedFile || drag) return;
  const id = ++seq;
  identify.disabled = true;
  try {
    msg.textContent = 'Identifying…';
    await ready;
    if (id !== seq) return;
    const data = await classify();
    if (id !== seq) return;
    const canvas = $('#preview');
    const [x,y,w,h] = region();
    const scale = Math.min(1, 960 / Math.max(w,h));
    canvas.width = Math.max(1, Math.round(w*scale));
    canvas.height = Math.max(1, Math.round(h*scale));
    canvas.getContext('2d').drawImage(img,x,y,w,h,0,0,canvas.width,canvas.height);
    render(data);
    step(2);
    $('#edit').focus({preventScroll:true});
    msg.textContent = 'Choose Edit crop to identify another part of this image.';
  } catch (error) {
    if (id !== seq) return;
    console.error(error);
    msg.textContent = 'Could not classify this image. Try another JPG, PNG or WebP.';
  } finally {
    if (id === seq) identify.disabled = false;
  }
};
const shortcut=/Mac|iPhone|iPad/.test(navigator.platform)?'⌘V':'Ctrl+V';
drop.querySelector('p').prepend(shortcut+' · ');
window.addEventListener('paste',event=>{
 const clipboard=event.clipboardData;
 if(!clipboard)return;
 const item=Array.from(clipboard.items).find(i=>i.kind==='file' && i.type.startsWith('image/'));
 const file=item?.getAsFile() ?? Array.from(clipboard.files).find(f=>f.type.startsWith('image/'));
 if(!file){
   msg.textContent='Copy the image itself, then press '+shortcut+'. Image links aren’t supported.';
   return;
 }
 event.preventDefault();
 run(file);
});
drop.onclick=()=>input.click();input.onchange=()=>{run(input.files[0]);input.value=''};
window.ondragover=e=>{e.preventDefault();drop.classList.add('active')};
window.ondragleave=()=>drop.classList.remove('active');
window.ondrop=e=>{e.preventDefault();drop.classList.remove('active');run(e.dataTransfer.files[0])};
