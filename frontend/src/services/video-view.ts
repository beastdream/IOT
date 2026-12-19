type Size={width:number;height:number}
type Position={x:number;y:number}
export function fitVideo(viewport:Size,aspectRatio:number):Size{
  const ratio=Number.isFinite(aspectRatio)&&aspectRatio>0?aspectRatio:16/9
  const width=Math.max(0,Math.min(viewport.width,viewport.height*ratio))
  return {width,height:width/ratio}
}
export function nextZoom(current:number,direction:number){
  return Math.min(4,Math.max(.5,Math.round((current+direction*.25)*100)/100))
}
export function clampPan(pan:Position,viewport:Size,fitted:Size,zoom:number):Position{
  const limitX=Math.max(0,(fitted.width*zoom-viewport.width)/2)
  const limitY=Math.max(0,(fitted.height*zoom-viewport.height)/2)
  return {x:Math.min(limitX,Math.max(-limitX,pan.x)),y:Math.min(limitY,Math.max(-limitY,pan.y))}
}
