// Mouse events and bounding rectangles both use CSS pixels, not framebuffer pixels.
export function relative(e:Pick<MouseEvent,'clientX'|'clientY'>,rect:DOMRect){
  return [(e.clientX-rect.left)/rect.width,1-(e.clientY-rect.top)/rect.height]
}
export function observeSize(element:Element,resize:()=>void){
  const observer=new ResizeObserver(resize)
  observer.observe(element)
  let scale=devicePixelRatio,query=matchMedia(`(resolution: ${scale}dppx)`)
  function refresh(){
    if(scale===devicePixelRatio)return
    query.removeEventListener('change',refresh)
    scale=devicePixelRatio;query=matchMedia(`(resolution: ${scale}dppx)`)
    query.addEventListener('change',refresh);resize()
  }
  query.addEventListener('change',refresh);window.addEventListener('resize',refresh)
  // WebView2 can change the device scale without a resize or media-query event.
  const timer=window.setInterval(refresh,500)
  return ()=>{window.clearInterval(timer);observer.disconnect();query.removeEventListener('change',refresh);window.removeEventListener('resize',refresh)}
}
