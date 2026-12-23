import {invoke} from '@tauri-apps/api/core'
import type {Session} from './data'

export const benchmark='__TM1_BENCH__' in window
export const fieldTimings:Record<string,number>={}
let generation=0
function offline(id:number,message:string){
  if(generation!==id)return
  generation=0;window.dispatchEvent(new CustomEvent('tm1-offline',{detail:message}))
}
window.addEventListener('tm1-exited',e=>offline((e as CustomEvent<number>).detail,'计算服务已退出，请重新连接。'))
export async function open(){
  const session=await invoke<Session & {generation:number}>('connect')
  generation=session.generation
  return session
}
export async function call<T>(method:string,args:Record<string,unknown>={}):Promise<T>{
  const id=generation
  if(!id)throw Error('计算服务未连接')
  try{
    const value=await invoke<T>(method,{...args,generation:id})
    if(generation!==id)throw Error('会话已失效')
    return value
  }catch(error){
    if(String(error).startsWith('计算服务已断开'))offline(id,String(error))
    throw error
  }
}
