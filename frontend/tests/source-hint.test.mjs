import test from 'node:test'
import assert from 'node:assert/strict'
import {sourceHint} from '../src/services/source-hint.ts'

test('a lost or frozen camera is explained',()=>{
  assert.match(sourceHint({state:'RUNNING',capture_state:'DISCONNECTED'}),/Mất kết nối/)
  assert.match(sourceHint({state:'RUNNING',capture_state:'SUSPECTED_FROZEN'}),/không thay đổi/)
})
test('no hint while frames arrive or when monitoring is stopped',()=>{
  assert.equal(sourceHint({state:'RUNNING',capture_state:'CONNECTED'}),null)
  assert.equal(sourceHint({state:'STOPPED',capture_state:'DISCONNECTED'}),null)
  assert.equal(sourceHint(null),null)
})
