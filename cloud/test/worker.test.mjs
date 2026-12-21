// The Worker's API, with a real SQLite database standing in for D1 and
// locally signed tokens standing in for Clerk's.
import assert from 'node:assert/strict';
import { webcrypto as crypto } from 'node:crypto';
import { readFileSync, existsSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { issuerFromPublishableKey, resetKeyCache, userPlans } from '../src/auth.js';
import worker, { planFor } from '../src/worker.js';
import APP from '../public/data/app.json' with { type: 'json' };

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const HOST = 'test-host-1.clerk.accounts.dev';
const PK = 'pk_test_' + Buffer.from(HOST + '$').toString('base64').replace(/=+$/, '');
const ORIGIN = 'https://inkos.example.workers.dev';

// --- stand-ins for the Workers runtime ---------------------------------------
class Stmt {
  constructor(db, sql, params = []) { this.db = db; this.sql = sql; this.params = params; }
  bind(...p) { return new Stmt(this.db, this.sql, p.map((v) => (v instanceof ArrayBuffer ? new Uint8Array(v) : v))); }
  async first() { return this.db.prepare(this.sql).get(...this.params) ?? null; }
  async all() { return { results: this.db.prepare(this.sql).all(...this.params) }; }
  async run() { this.db.prepare(this.sql).run(...this.params); return { success: true }; }
}
function d1() {
  const db = new DatabaseSync(':memory:');
  for (const f of ['0001_init.sql', '0002_tokens.sql']) db.exec(readFileSync(here(`../migrations/${f}`), 'utf8'));
  return { db, prepare: (sql) => new Stmt(db, sql) };
}
// Workers KV holding the weights, as upload_files.py uploads them: the INKOS 1
// files from public/weights/, plus in-memory entries (some stored in parts)
const MEM = new Map();
const kv = {
  async getWithMetadata(key, { type }) {
    assert.equal(type, 'stream');
    if (MEM.has(key)) { const { bytes, metadata } = MEM.get(key); return { value: new Blob([bytes]).stream(), metadata }; }
    const f = here('../public/' + key);
    if (!/^weights\/[a-z0-9_]+\.(json|bin)$/.test(key) || !existsSync(f)) return { value: null, metadata: null };
    const bytes = readFileSync(f);
    return { value: new Blob([bytes]).stream(), metadata: { size: bytes.length } };
  },
  async get(key, { type }) { return (await this.getWithMetadata(key, { type })).value; },
};
function storeKV(key, bytes, partSize) {
  const n = Math.ceil(bytes.length / partSize);
  for (let k = 1; k < n; k++) MEM.set(`${key}#${k}`, { bytes: bytes.subarray(k * partSize, (k + 1) * partSize), metadata: { part: k } });
  MEM.set(key, { bytes: bytes.subarray(0, partSize), metadata: n > 1 ? { size: bytes.length, parts: n } : { size: bytes.length } });
}
// The Workers runtime's FixedLengthStream, without the length check
globalThis.FixedLengthStream ??= class { constructor() { const t = new TransformStream(); this.readable = t.readable; this.writable = t.writable; } };

// --- tokens ------------------------------------------------------------------
const keyPair = await crypto.subtle.generateKey({ name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' }, true, ['sign', 'verify']);
const otherPair = await crypto.subtle.generateKey({ name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' }, true, ['sign', 'verify']);
const jwk = await crypto.subtle.exportKey('jwk', keyPair.publicKey);
const JWKS = JSON.stringify({ keys: [{ ...jwk, kid: 'ins_test', use: 'sig', alg: 'RS256' }] });
const b64u = (b) => Buffer.from(b).toString('base64url');

async function token(claims = {}, { kid = 'ins_test', key = keyPair.privateKey } = {}) {
  const now = Math.floor(Date.now() / 1000);
  const body = { sub: 'user_a', iss: `https://${HOST}`, azp: ORIGIN, exp: now + 60, nbf: now - 5, iat: now, sid: 'sess_1', v: 2, ...claims };
  const head = b64u(JSON.stringify({ alg: 'RS256', kid, typ: 'JWT' })) + '.' + b64u(JSON.stringify(body));
  const sig = await crypto.subtle.sign('RSASSA-PKCS1-v1_5', key, new TextEncoder().encode(head));
  return `${head}.${b64u(sig)}`;
}

function setup() {
  resetKeyCache();
  const env = { CLERK_PUBLISHABLE_KEY: PK, CLERK_JWKS_JSON: JWKS, DB: d1(), WEIGHTS: kv };
  const call = async (method, path, { tok, body, headers = {} } = {}) => {
    const h = { ...headers };
    if (tok) h.authorization = `Bearer ${tok}`;
    if (body !== undefined) h['content-type'] = 'application/json';
    const res = await worker.fetch(new Request(ORIGIN + path, { method, headers: h, body: body === undefined ? undefined : JSON.stringify(body) }), env);
    const type = res.headers.get('content-type') || '';
    return { status: res.status, body: type.includes('json') ? await res.json() : new Uint8Array(await res.arrayBuffer()), headers: res.headers };
  };
  return { env, call };
}

const tinyPNG = (size) => {
  const b = new Uint8Array(40);
  b.set([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82]);
  new DataView(b.buffer).setUint32(16, size);
  new DataView(b.buffer).setUint32(20, size);
  b[24] = 1;
  return Buffer.from(b).toString('base64');
};

// --- tests -------------------------------------------------------------------
test('publishable key decodes to the Frontend API issuer', () => {
  assert.equal(issuerFromPublishableKey(PK), `https://${HOST}`);
  assert.throws(() => issuerFromPublishableKey('sk_test_x'));
});

test('plan claims map to INKOS plans; the best plan wins', () => {
  assert.deepEqual(userPlans({ pla: 'u:user_plus,o:org_plan' }), ['user_plus']);
  assert.equal(planFor({}).id, 'free');
  assert.equal(planFor({ pla: 'u:free_user' }).id, 'free');
  assert.equal(planFor({ pla: 'u:user_plus' }).id, 'plus');
  assert.equal(planFor({ pla: 'u:user_pro' }).id, 'studio');
  assert.equal(planFor({ pla: 'u:user_ultra' }).id, 'ultra');
  assert.equal(planFor({ pla: 'o:user_pro' }).id, 'free');           // organisation plans are not user plans
  assert.equal(planFor({ pla: 'u:free_user,u:user_pro' }).id, 'studio');
});

test('anything but a valid Clerk session token is refused', async () => {
  const { call } = setup();
  assert.equal((await call('GET', '/api/config')).status, 200);
  assert.equal((await call('GET', '/api/me')).status, 401);
  const now = Math.floor(Date.now() / 1000);
  const bad = [
    'not-a-token',
    await token({ exp: now - 100 }),                                   // expired
    await token({ iss: 'https://evil.clerk.accounts.dev' }),            // another instance
    await token({ azp: 'https://evil.example' }),                       // issued for another site
    await token({ sts: 'pending' }),
    await token({}, { kid: 'unknown' }),
    await token({}, { key: otherPair.privateKey }),                     // forged signature
  ];
  for (const t of bad) {
    const r = await call('GET', '/api/me', { tok: t });
    assert.equal(r.status, 401, JSON.stringify(r.body));
    assert.equal(r.body.signIn, true);
  }
  const ok = await call('GET', '/api/me', { tok: await token() });
  assert.equal(ok.status, 200);
  assert.equal(ok.body.userId, 'user_a');
  assert.equal(ok.body.plan.id, 'free');
});

test('config exposes only the public key', async () => {
  const { call } = setup();
  const r = await call('GET', '/api/config');
  assert.deepEqual(r.body, { publishableKey: PK, frontendApi: `https://${HOST}` });
});

test('weights are only served to plans that include the model', async () => {
  const { call } = setup();
  assert.equal((await call('GET', '/weights/inkos1.json')).status, 401);
  const basic = await token();
  const r = await call('GET', '/weights/inkos1.json', { tok: basic });
  assert.equal(r.status, 200);
  assert.equal(r.headers.get('cache-control'), 'private, max-age=86400');
  assert.equal((await call('GET', '/weights/inkos1_1.bin', { tok: basic })).status, 403);
  assert.equal((await call('GET', '/weights/inkos1_1.json', { tok: await token({ pla: 'u:user_plus' }) })).status, 200);
  assert.equal((await call('GET', '/weights/inkos1_pro.bin', { tok: await token({ pla: 'u:user_pro' }) })).status, 404);   // Pro: /weights/<id>/<file>
  assert.equal((await call('GET', '/weights/inkos1/step.onnx', { tok: basic })).status, 404);
  assert.equal((await call('GET', '/weights/nope.bin', { tok: basic })).status, 400);
  assert.equal((await call('GET', '/weights/%2e%2e%2fdata%2fapp.json', { tok: basic })).status, 404);
  assert.equal((await call('GET', '/weights/inkos1_1%2ebin', { tok: basic })).status, 404);
});

test('the temporary weights export needs its exact token and switches off at its end time', async () => {
  const { env, call } = setup();
  const secret = 'export-test-token-0123456789';
  const asExport = (path, tok = secret, method = 'GET') => call(method, path, { tok });
  assert.equal((await asExport('/weights/inkos1.json')).status, 401);                   // no secrets set: off
  env.WEIGHTS_EXPORT_TOKEN = secret;
  assert.equal((await asExport('/weights/inkos1.json')).status, 401);                   // no end time: off
  env.WEIGHTS_EXPORT_UNTIL = new Date(Date.now() + 3600e3).toISOString();
  assert.equal((await asExport('/weights/inkos1.json')).status, 200);
  assert.equal((await asExport('/weights/inkos_motion1.json')).status, 200);            // every model, whatever the plans
  assert.equal((await asExport('/weights/inkos1.json', secret + 'x')).status, 401);
  assert.equal((await asExport('/weights/inkos1.json', secret.slice(0, -1))).status, 401);
  assert.equal((await asExport('/weights/inkos1.json', secret, 'POST')).status, 404);
  assert.equal((await asExport('/weights/nope.json')).status, 404);
  assert.equal((await asExport('/weights/inkos1/step.onnx')).status, 404);
  assert.equal((await call('GET', '/api/me', { tok: secret })).status, 401);            // only /weights/
  env.WEIGHTS_EXPORT_UNTIL = new Date(Date.now() - 1000).toISOString();
  assert.equal((await asExport('/weights/inkos1.json')).status, 401);                   // expired
});

test('generation tickets charge tokens against the daily allowance, atomically', async () => {
  const { env, call } = setup();
  const day = new Date().toISOString().slice(0, 10);
  const free = await token();
  let r = await call('POST', '/api/generations', { tok: free, body: { model: 'inkos1_1', size: 512 } });
  assert.equal(r.status, 403);
  assert.match(r.body.error, /INKOS 1.1 is not part of the Free plan/);
  assert.equal(r.body.upgrade, true);
  r = await call('POST', '/api/generations', { tok: free, body: { model: 'inkos1', size: 1024 } });
  assert.equal(r.status, 403);
  assert.match(r.body.error, /up to 512 px/);
  r = await call('POST', '/api/generations', { tok: free, body: { model: 'inkos1', size: 512 } });
  assert.equal(r.status, 200);
  assert.equal(r.body.cost, 1000);
  assert.deepEqual([r.body.usage.tokens, r.body.usage.limit, r.body.usage.percent, r.body.usage.images], [1000, 30000, 3.3, 1]);
  env.DB.db.prepare('UPDATE usage SET tokens = 29500').run();
  r = await call('POST', '/api/generations', { tok: free, body: { model: 'inkos1', size: 256 } });
  assert.equal(r.status, 403);
  assert.match(r.body.error, /more than is left of today's usage/);
  assert.equal(env.DB.db.prepare("SELECT tokens FROM usage WHERE user_id = 'user_a'").get().tokens, 29500);

  // plans: Plus has INKOS 1 Pro but not 1.1 Pro; the cost follows steps and size; steps are checked
  const plus = await token({ sub: 'user_b', pla: 'u:user_plus' });
  assert.equal((await call('POST', '/api/generations', { tok: plus, body: { model: 'inkos1_1_pro', size: 512, steps: 16 } })).status, 403);
  r = await call('POST', '/api/generations', { tok: plus, body: { model: 'inkos1_pro', size: 512, steps: 16 } });
  assert.equal(r.status, 200);
  assert.equal(r.body.cost, 17600);
  for (const steps of [undefined, 4, 65, 16.5, 'x']) {
    r = await call('POST', '/api/generations', { tok: plus, body: { model: 'inkos1_pro', size: 512, steps } });
    assert.equal(r.status, 400, String(steps));
  }
  const studio = await token({ sub: 'user_s', pla: 'u:user_pro' });
  assert.equal((await call('POST', '/api/generations', { tok: studio, body: { model: 'inkos1_1_pro', size: 1024, steps: 32 } })).body.cost, 49280);
  r = await call('POST', '/api/generations', { tok: studio, body: { model: 'inkos_motion1', size: 256 } });
  assert.equal(r.status, 403);                                                       // the MOTION models are Ultra only
  assert.match(r.body.error, /INKOS MOTION 1 is not part of the Studio plan/);
  const ultra = await token({ sub: 'user_u', pla: 'u:user_ultra' });
  r = await call('GET', '/api/me', { tok: ultra });
  assert.deepEqual([r.body.plan.id, r.body.usage.limit], ['ultra', 3000000]);
  assert.equal((await call('POST', '/api/generations', { tok: ultra, body: { model: 'inkos_motion1', size: 512 } })).body.cost, 5000);
  assert.equal((await call('POST', '/api/generations', { tok: ultra, body: { model: 'inkos_motion1_pro', size: 256, steps: 16 } })).body.cost, 48000);
  assert.equal((await call('POST', '/api/generations', { tok: ultra, body: { model: 'inkos_motion1_pro', size: 1024, steps: 16 } })).status, 400);

  // concurrent tickets never exceed the allowance
  env.DB.db.prepare("INSERT INTO usage (user_id, day, images, tokens) VALUES ('user_c', ?, 0, 145000)").run(day);
  const plus2 = await token({ sub: 'user_c', pla: 'u:user_plus' });
  const res = await Promise.all(Array.from({ length: 12 }, () => call('POST', '/api/generations', { tok: plus2, body: { model: 'inkos1_1', size: 1024 } })));
  assert.equal(res.filter((x) => x.status === 200).length, 4);             // 4 x 1,200 tokens fit in the last 5,000
  assert.equal(env.DB.db.prepare("SELECT tokens FROM usage WHERE user_id = 'user_c'").get().tokens, 149800);
});

test('projects follow the plan; the gallery is private to each user', async () => {
  const { call } = setup();
  const basic = await token();
  let r = await call('POST', '/api/projects', { tok: basic, body: { name: 'Second' } });
  assert.equal(r.status, 403);
  const plus = await token({ pla: 'u:user_plus' });
  r = await call('POST', '/api/projects', { tok: plus, body: { name: 'Second' } });
  assert.deepEqual(r.body.projects, ['default', 'Second']);
  assert.equal((await call('POST', '/api/projects', { tok: plus, body: { name: '../x' } })).status, 400);

  r = await call('POST', '/api/gallery', { tok: plus, body: { project: 'Second', png: tinyPNG(512), meta: { model: 'inkos1_1', prompt: 'red heart', seed: 4 } } });
  assert.equal(r.status, 201);
  const id = r.body.id;
  assert.equal(r.body.meta.size, 512);
  assert.equal(r.body.meta.weights.target_epochs, 10000);
  // basic users may not save 1024 px or colour images
  assert.equal((await call('POST', '/api/gallery', { tok: basic, body: { png: tinyPNG(1024), meta: { model: 'inkos1' } } })).status, 403);
  assert.equal((await call('POST', '/api/gallery', { tok: basic, body: { png: tinyPNG(256), meta: { model: 'inkos1_1' } } })).status, 403);
  assert.equal((await call('POST', '/api/gallery', { tok: plus, body: { png: Buffer.from('hello').toString('base64'), meta: { model: 'inkos1' } } })).status, 400);

  r = await call('GET', '/api/gallery?project=Second', { tok: plus });
  assert.equal(r.body.images.length, 1);
  assert.equal(r.body.images[0].meta.prompt, 'red heart');
  r = await call('GET', `/api/gallery/${id}?download=1`, { tok: plus });
  assert.equal(r.status, 200);
  assert.equal(r.headers.get('content-type'), 'image/png');
  assert.match(r.headers.get('content-disposition'), /attachment/);
  assert.deepEqual([...r.body.subarray(0, 4)], [137, 80, 78, 71]);
  const stranger = await token({ sub: 'user_z', pla: 'u:user_plus' });
  assert.equal((await call('GET', `/api/gallery/${id}`, { tok: stranger })).status, 404);
  await call('DELETE', `/api/gallery/${id}`, { tok: stranger });
  assert.equal((await call('GET', `/api/gallery/${id}`, { tok: plus })).status, 200);
  await call('DELETE', `/api/gallery/${id}`, { tok: plus });
  assert.equal((await call('GET', `/api/gallery/${id}`, { tok: plus })).status, 404);
});

test('the app itself is served without sign-in, from the Worker bundle', async () => {
  const { call } = setup();
  for (const [path, type] of [['/', 'text/html'], ['/app.js', 'text/javascript'], ['/engine/model.js', 'text/javascript'],
    ['/style.css', 'text/css'], ['/data/app.json', 'application/json'], ['/data/font.json', 'application/json']]) {
    const r = await call('GET', path);
    assert.equal(r.status, 200, path);
    assert.ok(r.headers.get('content-type').startsWith(type), path);
  }
  assert.equal((await call('GET', '/nope.html')).status, 404);
  assert.equal((await call('GET', '/weights/inkos1.bin')).status, 401);          // never served as a static file
  assert.equal((await call('GET', '/test/fixtures.json')).status, 404);
});

test('weights stream from KV with their size', async () => {
  const { call } = setup();
  const r = await call('GET', '/weights/inkos1.bin', { tok: await token() });
  assert.equal(r.status, 200);
  assert.equal(r.headers.get('content-type'), 'application/octet-stream');
  assert.equal(r.body.length, readFileSync(here('../public/weights/inkos1.bin')).length);
});

test('Pro graphs follow the plans, stored in parts and streamed back whole', async () => {
  const { call } = setup();
  const pro = APP.models.find((m) => m.id === 'inkos1_1_pro');
  assert.equal(pro.engine, 'pro');
  const bytes = new Uint8Array(250_000).map((_, i) => (i * 31 + 7) & 255);
  storeKV('weights/inkos1_1_pro/step.onnx', bytes, 100_000);           // 3 parts
  storeKV('weights/inkos1_1_pro/manifest.json', new TextEncoder().encode('{"model":"inkos1_1_pro"}'), 1 << 20);
  storeKV('weights/inkos1_pro/manifest.json', new TextEncoder().encode('{"model":"inkos1_pro"}'), 1 << 20);
  for (const pla of [undefined, 'u:user_plus']) {
    const r = await call('GET', '/weights/inkos1_1_pro/step.onnx', { tok: await token(pla ? { pla } : {}) });
    assert.equal(r.status, 403);
    assert.equal(r.body.upgrade, true);
  }
  assert.equal((await call('GET', '/weights/inkos1_pro/manifest.json', { tok: await token() })).status, 403);              // Free
  assert.equal((await call('GET', '/weights/inkos1_pro/manifest.json', { tok: await token({ pla: 'u:user_plus' }) })).status, 200);
  const studio = await token({ pla: 'u:user_pro' });
  const r = await call('GET', '/weights/inkos1_1_pro/step.onnx', { tok: studio });
  assert.equal(r.status, 200);
  assert.equal(r.headers.get('content-type'), 'application/octet-stream');
  assert.deepEqual(r.body, bytes);
  const m = await call('GET', '/weights/inkos1_1_pro/manifest.json', { tok: studio });
  assert.deepEqual(m.body, { model: 'inkos1_1_pro' });
  assert.equal((await call('GET', '/weights/inkos1_1_pro/refiner.onnx', { tok: studio })).status, 404);    // not uploaded
  assert.equal((await call('GET', '/weights/inkos1_1_pro/%2e%2e%2fstep.onnx', { tok: studio })).status, 404);
  assert.equal((await call('GET', '/weights/inkos1_1_pro/step.onnx')).status, 401);
});

test('onnxruntime-web is public, versioned and only from its own keys', async () => {
  const { call } = setup();
  storeKV('ort/1.31.1/ort-wasm-simd-threaded.asyncify.wasm', new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 9, 9]), 4);
  const r = await call('GET', '/ort/1.31.1/ort-wasm-simd-threaded.asyncify.wasm');
  assert.equal(r.status, 200);
  assert.equal(r.headers.get('content-type'), 'application/wasm');
  assert.ok(r.headers.get('cache-control').includes('immutable'));
  assert.deepEqual([...r.body], [0, 97, 115, 109, 1, 0, 0, 0, 9, 9]);
  for (const p of ['/ort/1.31.1/ort.webgpu.bundle.min.mjs', '/ort/latest/ort.wasm', '/ort/1.31.1/../weights/inkos1.bin',
    '/ort/1.31.1/evil.js', '/ort/1.31.1/ort%2fx.wasm']) {
    assert.notEqual((await call('GET', p)).status, 200, p);
  }
});
