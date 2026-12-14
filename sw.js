/* DST Uganda demo: offline service worker.
   What is kept, and why:
   - The page, its icons, the map library and the fonts: so the app opens with no internet.
   - Prepared forecasts, notices and greenness files: newest copy when online, last saved copy offline
     (each carries its own issue or publish date, which the page shows).
   - The farm's own daily records since 1981 (Open-Meteo archive): saved when the farm is set, used offline.
     They are past observations, so an older copy is still true; the page reports the period they cover.
   - Place names (OpenStreetMap): stable, so a saved copy is fine.
   - Satellite map tiles that were viewed, plus a small area around the farm, kept for 30 days.
   Never kept: live weather and short-range or seasonal forecasts (api / seasonal-api.open-meteo.com).
   An old "today" shown as today would mislead; offline, the page falls back to the prepared forecast
   for the 50 km area and says so. */
const VERSION = "2026-12-15a";
const SHELL = "dst-shell-" + VERSION, DATA = "dst-data-v1", TILES = "dst-tiles-v1";
const TILE_MAX = 3000, TILE_DAYS = 30;
const LEAFLET = ["https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js",
                 "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css"];
const FONTS = "https://fonts.googleapis.com/css2?family=Archivo:wght@500;700;800&family=Public+Sans:ital,wght@0,400;0,600;0,700;1,400&family=JetBrains+Mono:wght@400;600&display=swap";
const PRECACHE = ["./", "manifest.webmanifest", "icons/icon-192.png", "icons/icon-512.png",
                  "icons/icon-maskable-512.png", "icons/apple-touch-icon.png", ...LEAFLET, FONTS];

self.addEventListener("install", e => {
  e.waitUntil((async () => {
    const c = await caches.open(SHELL);
    /* one by one, so a blocked font or CDN does not stop the page itself being saved */
    await Promise.all(PRECACHE.map(u => c.add(new Request(u, {cache: "reload"})).catch(() => {})));
    await self.skipWaiting();
  })());
});
self.addEventListener("activate", e => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k.startsWith("dst-shell-") && k !== SHELL) await caches.delete(k);
    await self.clients.claim();
  })());
});

const TILE_HOST = "server.arcgisonline.com";
const isTile = u => u.hostname === TILE_HOST && u.pathname.includes("/MapServer/tile/");
/* the archive URL ends a week before today, so it changes every day: key it without the dates */
function dataKey(u){
  if (u.hostname === "archive-api.open-meteo.com"){ const k = new URL(u); k.searchParams.delete("end_date"); return k.href; }
  return u.href;
}
const NEVER = new Set(["api.open-meteo.com", "seasonal-api.open-meteo.com", "overpass-api.de"]);

self.addEventListener("fetch", e => {
  const r = e.request; if (r.method !== "GET") return;
  const u = new URL(r.url);
  if (NEVER.has(u.hostname)) return;                                    /* live: network only */
  if (r.mode === "navigate" && u.origin === location.origin) return e.respondWith(page(r));
  if (isTile(u)) return e.respondWith(tile(r));
  if (u.hostname === "raw.githubusercontent.com" || u.hostname === "archive-api.open-meteo.com" ||
      u.hostname === "nominatim.openstreetmap.org" ||
      (u.origin === location.origin && /\/(forecasts|notices)\.json$|\/greenness\//.test(u.pathname)))
    return e.respondWith(fresh(r, dataKey(u)));
  if (u.origin === location.origin || ["cdnjs.cloudflare.com", "cdn.jsdelivr.net", "fonts.googleapis.com", "fonts.gstatic.com"].includes(u.hostname))
    return e.respondWith(kept(r));
});

/* the page: newest when the network answers within 4 s (slow 2G included), else the saved copy */
async function page(r){
  const c = await caches.open(SHELL);
  const net = fetch(r).then(res => { if (res.ok) c.put("./", res.clone()); return res; });
  const saved = await c.match("./");
  if (!saved) return net.catch(() => new Response("DST Uganda needs the internet the first time it is opened.", {status: 503, headers: {"Content-Type": "text/plain; charset=utf-8"}}));
  return Promise.race([net.catch(() => saved), new Promise(ok => setTimeout(() => ok(saved), 4000))]);
}
/* versioned files (library, fonts, icons): saved copy first */
async function kept(r){
  const c = await caches.open(SHELL), hit = await c.match(r);
  if (hit) return hit;
  const res = await fetch(r); if (res.ok || res.type === "opaque") c.put(r, res.clone()); return res;
}
/* dated data: newest when online, saved copy offline */
async function fresh(r, key){
  const c = await caches.open(DATA);
  try { const res = await fetch(r); if (res.ok) await c.put(key, res.clone()); return res; }
  catch (err){ const hit = await c.match(key); if (hit) return hit; throw err; }
}
/* map tiles: saved copy first (kept TILE_DAYS days), else the network */
async function tile(r){
  const c = await caches.open(TILES), hit = await c.match(r.url);
  if (hit && Date.now() - +(hit.headers.get("x-saved") || 0) < TILE_DAYS * 864e5) return hit;
  try { const res = await fetch(r.url, {mode: "cors"}); if (res.ok) await putTile(c, r.url, res.clone()); return res; }
  catch (err){ if (hit) return hit; throw err; }
}
async function putTile(c, url, res){
  const h = new Headers(res.headers); h.set("x-saved", String(Date.now()));
  await c.put(url, new Response(await res.blob(), {status: 200, headers: h}));
}
async function trimTiles(){
  const c = await caches.open(TILES), keys = await c.keys();
  for (const k of keys.slice(0, Math.max(0, keys.length - TILE_MAX))) await c.delete(k);   /* oldest first */
}

/* the page asks for the map around a newly set farm: a wide view (about 8 km) and the farm itself (about 1 km) */
const LAYERS = [["World_Imagery", 18], ["Reference/World_Transportation", 16], ["Reference/World_Boundaries_and_Places", 16]];
function tilesAround(lat, lon){
  const out = [];
  const xy = (z, la, lo) => { const n = 2 ** z, rad = la * Math.PI / 180;
    return [Math.floor((lo + 180) / 360 * n), Math.floor((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2 * n)]; };
  for (const [layer, top] of LAYERS){
    const base = layer.includes("/") ? layer : "World_Imagery";
    for (let z = 10; z <= top; z++){
      const km = z <= 13 ? 8 : z <= 16 ? 1.2 : 0.4, dLat = km / 111, dLon = km / (111 * Math.cos(lat * Math.PI / 180));
      const [x0, y0] = xy(z, lat + dLat, lon - dLon), [x1, y1] = xy(z, lat - dLat, lon + dLon);
      for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++)
        out.push(`https://${TILE_HOST}/ArcGIS/rest/services/${base}/MapServer/tile/${z}/${y}/${x}`);
    }
  }
  return out;
}
async function saveArea(lat, lon, client){
  const c = await caches.open(TILES), list = tilesAround(lat, lon); let done = 0, saved = 0;
  const next = async () => { while (list.length){ const url = list.shift();
    try { const hit = await c.match(url); if (hit){ saved++; } else { const res = await fetch(url, {mode: "cors"}); if (res.ok){ await putTile(c, url, res); saved++; } } } catch (e){}
    done++; } };
  const total = list.length;
  await Promise.all(Array.from({length: 4}, next));
  await trimTiles();
  if (client) client.postMessage({type: "area-saved", saved, total});
}
self.addEventListener("message", e => {
  const m = e.data || {};
  if (m.type === "save-area" && isFinite(m.lat) && isFinite(m.lon)) e.waitUntil(saveArea(+m.lat, +m.lon, e.source));
});
