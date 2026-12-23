// Equally spaced sRGB anchors: ColorBrewer RdYlBu (reversed) and 33 samples
// from the Turbo, Plasma, Viridis and Inferno reference tables in Matplotlib.
const anchors={
  Plasma:'0d0887 220690 310597 3f049c 4c02a1 5901a5 6600a7 7201a8 7e03a8 8a09a5 9511a1 a01a9c aa2395 b32c8e bc3587 c43e7f cc4778 d35171 da5a6a e06363 e66c5c eb7655 f0804e f58b47 f89540 fba139 fdac33 feb82c fdc527 fcd225 f8df25 f4ed27 f0f921',
  RdYlBu_r:'313695 4575b4 74add1 abd9e9 e0f3f8 ffffbf fee090 fdae61 f46d43 d73027 a50026',
  Turbo:'30123b 392a73 4040a2 4456c7 466be3 4680f6 4294ff 37a8fa 28bceb 1ccdd8 18ddc2 1fe9af 32f298 4ef97d 6dfe62 8bff4b a4fc3c b9f635 cdec34 dfdf37 eecf3a f8be39 fdac34 fe962b fb7e21 f46617 eb500e df3f08 d02f05 be2102 a91601 920b01 7a0403',
  Viridis:'440154 470d60 48186a 482374 472d7b 453781 424086 3e4989 3b528b 375b8d 33638d 2f6b8e 2c728e 297a8e 26828e 23898e 21918c 1f988b 1fa088 22a785 28ae80 32b67a 3fbc73 4ec36b 5ec962 70cf57 84d44b 98d83e addc30 c2df23 d8e219 ece51b fde725',
  Inferno:'000004 040312 0b0724 150b37 210c4a 2f0a5b 3d0965 4a0c6b 57106e 64156e 71196e 7d1e6d 8a226a 972766 a32c61 b0315b bc3754 c73e4c d24644 db503b e45a31 eb6628 f1731d f68013 f98e09 fb9d07 fcac11 fbbc21 f9cb35 f5db4c f2ea69 f3f68a fcffa4',
}
export type ColorMap=keyof typeof anchors
export type Limits=[number,number]
export const defaultMap:ColorMap='Turbo'
export const mapNames:Record<ColorMap,string>={
  Turbo:'极速彩虹',Plasma:'等离子体',Inferno:'炽焰热像',Viridis:'翠绿蓝紫',RdYlBu_r:'冷暖蓝红',
}
export const maps=Object.keys(mapNames) as ColorMap[]
function makeTable(name:ColorMap){
  const stops=anchors[name].split(' ').map(s=>[0,2,4].map(i=>parseInt(s.slice(i,i+2),16)))
  const bytes=new Uint8Array(256*4),css:string[]=[]
  for(let i=0;i<256;i++){
    const x=i*(stops.length-1)/255,j=Math.min(stops.length-2,Math.floor(x))
    for(let c=0;c<3;c++)bytes[4*i+c]=Math.round(stops[j][c]+(x-j)*(stops[j+1][c]-stops[j][c]))
    bytes[4*i+3]=255
    css.push(`rgb(${bytes[4*i]},${bytes[4*i+1]},${bytes[4*i+2]})`)
  }
  const ramp=css.join(',')
  return {bytes,css,gradient:`linear-gradient(to top in srgb,${ramp})`,preview:`linear-gradient(to right in srgb,${ramp})`}
}
export const tables=Object.fromEntries(maps.map(name=>[name,makeTable(name)])) as Record<ColorMap,ReturnType<typeof makeTable>>
export function colorIndex(value:number,[lo,hi]:Limits){
  return hi===lo?128:Math.round(255*Math.min(1,Math.max(0,(value-lo)/(hi-lo))))
}
export function extent(values:Float64Array):Limits{
  let lo=Infinity,hi=-Infinity
  for(const t of values){lo=Math.min(lo,t);hi=Math.max(hi,t)}
  return [lo,hi]
}
