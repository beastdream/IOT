import test from 'node:test'
import assert from 'node:assert/strict'
import {fitVideo,clampPan,nextZoom} from '../src/services/video-view.ts'

test('fullscreen fits the full image without stretching a 16:9 source',()=>{
  const size=fitVideo({width:1920,height:900},16/9)
  assert.deepEqual(size,{width:1600,height:900})
})
test('portrait video remains inside a wide viewport',()=>{
  const size=fitVideo({width:1280,height:720},9/16)
  assert.equal(size.height,720);assert.equal(size.width,405)
})
test('zoom cannot shrink below 50 percent or exceed 400 percent',()=>{
  assert.equal(nextZoom(.5,-1),.5);assert.equal(nextZoom(4,1),4)
  assert.equal(nextZoom(1,1),1.25)
})
test('panning cannot move the zoomed picture completely out of view',()=>{
  const viewport={width:640,height:360}
  assert.deepEqual(clampPan({x:10000,y:-10000},viewport,viewport,2),{x:320,y:-180})
  assert.deepEqual(clampPan({x:100,y:100},viewport,viewport,1),{x:0,y:0})
})
test('leaving fullscreen clamps the pan to the resized frame',()=>{
  assert.deepEqual(clampPan({x:600,y:300},{width:640,height:360},{width:640,height:360},1.5),{x:160,y:90})
})
