'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const htmlPath = path.join(__dirname, '..', 'static', 'index.html');
const html = fs.readFileSync(htmlPath, 'utf8');
const start = html.indexOf('  function formatLogMessage(value){');
const end = html.indexOf('\n  function addLog(', start);

assert.notEqual(start, -1, 'formatLogMessage deve existir no painel.');
assert.notEqual(end, -1, 'addLog deve vir logo após o formatador.');

const functionSource = html.slice(start, end).trim();
const formatLogMessage = vm.runInNewContext('(' + functionSource + ')', { Error });

assert.equal(formatLogMessage('Mensagem normal'), 'Mensagem normal');
assert.equal(
  formatLogMessage({ code: 'InvalidToken', message: 'Token inválido ou expirado.' }),
  'InvalidToken: Token inválido ou expirado.'
);
assert.equal(
  formatLogMessage({ detail: { field: 'account_id', reason: 'not_found' } }),
  '{"field":"account_id","reason":"not_found"}'
);
assert.equal(formatLogMessage(null), '');
assert.equal(formatLogMessage(undefined), '');
assert.equal(formatLogMessage(new Error('Falha de rede')), 'Falha de rede');

const circular = {};
circular.self = circular;
assert.equal(formatLogMessage(circular), '[detalhes do erro indisponíveis]');

assert.match(html, /const safeMessage=formatLogMessage\(message\)/);
assert.match(html, /formatLogMessage\(data\.error\.message\|\|data\.error/);
assert.match(html, /formatLogMessage\(reason&&reason\.message/);
assert.doesNotMatch(html, /String\(data\.error\.message\|\|/);

process.stdout.write('EVENT_LOG_FORMATTING=PASS\\n');
