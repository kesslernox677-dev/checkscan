const CACHE='checkscan-v6';
const FILES=["./", "app.js", "icons/icon-192.png", "icons/icon-512.png", "index.html", "manifest.json", "style.css", "vendor/core/tesseract-core-lstm.wasm.js", "vendor/core/tesseract-core-relaxedsimd-lstm.wasm.js", "vendor/core/tesseract-core-simd-lstm.wasm.js", "vendor/jszip.min.js", "vendor/lang/eng.traineddata.gz", "vendor/opencv.js", "vendor/tesseract.min.js", "vendor/worker.min.js"];
self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(FILES)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(n=>n!==CACHE).map(n=>caches.delete(n)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{if(e.request.method==='GET')e.respondWith(caches.match(e.request,{ignoreSearch:true}).then(r=>r||fetch(e.request)))});
