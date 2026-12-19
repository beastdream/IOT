import test from 'node:test'
import assert from 'node:assert/strict'
import {startSessionPolling} from '../src/services/polling.ts'

const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms))

test('signed-out session never polls protected endpoints',async()=>{
  let probes=0,refreshes=0,required=0
  const stop=startSessionPolling({session:async()=>{probes++;return {authenticated:false,configured:true}},
    refresh:async()=>{refreshes++},onRequired:()=>required++,onConnected:()=>{},onOffline:()=>{},interval:5})
  await wait(40);stop()
  assert.equal(probes,1);assert.equal(refreshes,0);assert.equal(required,1)
})

test('expired session stops after its first 401',async()=>{
  let refreshes=0,required=0
  const stop=startSessionPolling({session:async()=>({authenticated:true,configured:true}),
    refresh:async()=>{refreshes++;throw {status:401}},onRequired:()=>required++,onConnected:()=>{},onOffline:()=>{},interval:5})
  await wait(40);stop()
  assert.equal(refreshes,1);assert.equal(required,1)
})

test('authenticated polling is serial and cleanup cancels retries',async()=>{
  let pending=0,maximum=0,refreshes=0
  const stop=startSessionPolling({session:async()=>({authenticated:true,configured:true}),
    refresh:async()=>{refreshes++;pending++;maximum=Math.max(maximum,pending);await wait(15);pending--},
    onRequired:()=>assert.fail('unexpected logout'),onConnected:()=>{},onOffline:()=>{},interval:2})
  await wait(65);stop();const count=refreshes;await wait(40)
  assert.ok(count>=2);assert.equal(maximum,1);assert.equal(refreshes,count)
})

test('network failure retries the public session probe before protected requests',async()=>{
  let probes=0,refreshes=0,offline=0,connected=0
  const stop=startSessionPolling({session:async()=>{probes++;if(probes===1)throw new Error('offline');return {authenticated:true,configured:true}},
    refresh:async()=>{refreshes++},onRequired:()=>{},onConnected:()=>connected++,onOffline:()=>offline++,interval:5})
  await wait(35);stop()
  assert.equal(offline,1);assert.equal(probes,2);assert.ok(refreshes>0);assert.ok(connected>0)
})
