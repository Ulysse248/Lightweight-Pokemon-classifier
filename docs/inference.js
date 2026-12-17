const $ = selector => document.querySelector(selector);
const drop = $('#drop'), input = $('input'), img = $('img');
const msg = $('#status'), badge = $('header small');
let seq = 0, species = [], session;

async function initialize() {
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
  const w = source.naturalWidth, h = source.naturalHeight;
  const scale = size / Math.max(w, h);
  const width = Math.max(1, Math.round(w * scale));
  const height = Math.max(1, Math.round(h * scale));
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, Math.round((size-width)/2), Math.round((size-height)/2), width, height);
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

async function run(file) {
  if (!file) return;
  const id = ++seq;
  render();
  img.hidden = true;
  if (img.src) URL.revokeObjectURL(img.src);
  if (!['image/jpeg','image/png','image/webp'].includes(file.type) || file.size > 20*1024**2) {
    msg.textContent = 'Choose a JPG, PNG or WebP up to 20 MB.';
    return;
  }
  img.src = URL.createObjectURL(file);
  try {
    await img.decode();
    if (id !== seq) return;
    if (img.naturalWidth * img.naturalHeight > 32000000) {
      msg.textContent = 'Choose an image under 32 megapixels.';
      return;
    }
    img.hidden = false;
    msg.textContent = session ? 'Identifying…' : 'Waiting for the model…';
    await ready;
    if (id !== seq) return;
    if (!session) {
      msg.textContent = 'Model unavailable. Check your connection and refresh.';
      return;
    }
    const image = preprocess(img);
    const start = performance.now();
    const {logits} = await session.run({image});
    const ms = performance.now() - start;
    if (id !== seq) return;
    render({ms, predictions: rank(logits.data)});
    msg.textContent = 'Click, drop or paste another image to try again.';
  } catch (error) {
    if (id !== seq) return;
    console.error(error);
    msg.textContent = 'Could not classify this image. Try another JPG, PNG or WebP.';
  }
}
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
