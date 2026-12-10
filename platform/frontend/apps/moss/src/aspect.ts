import { reactive } from 'vue';

export type AspectRatio='1:1'|'16:9'|'9:16';
export const aspectNames:Record<AspectRatio,string>={'16:9':'电脑宽屏','9:16':'手机竖屏','1:1':'正方形'};
// 默认值对应 MOSS-Image；后端 /api/model 返回 Qwen-Image 档案时会覆盖为 1024 级尺寸。
export const aspectSizes=reactive<Record<AspectRatio,{width:number;height:number}>>({
 '16:9':{width:768,height:432},
 '9:16':{width:432,height:768},
 '1:1':{width:512,height:512},
});
export function aspectOptionsFor(sizes=aspectSizes):{label:string;value:AspectRatio}[] {
 return (['16:9','9:16','1:1'] as AspectRatio[]).map(value=>({label:`${aspectNames[value]} · ${value} · ${sizes[value].width} × ${sizes[value].height}`,value}));
}
export const aspectOptions:{label:string;value:AspectRatio}[]=aspectOptionsFor();
export function setAspectSizes(next:Record<string,[number,number]>) {
 for(const key of Object.keys(aspectSizes) as AspectRatio[]){
  const size=next[key];
  if(Array.isArray(size)&&size.length===2)aspectSizes[key]={width:size[0],height:size[1]};
 }
}
export function defaultAspect(width:number):AspectRatio {return width<700?'9:16':'16:9'}
export function inferAspect(job:{aspect_ratio?:string;width:number;height:number}):AspectRatio {
 if(job.aspect_ratio==='16:9'||job.aspect_ratio==='9:16'||job.aspect_ratio==='1:1')return job.aspect_ratio;
 return job.width>job.height?'16:9':job.width<job.height?'9:16':'1:1';
}
export function aspectDimensions(ratio:string):{width:number;height:number} {
 return ratio==='16:9'?aspectSizes['16:9']:ratio==='9:16'?aspectSizes['9:16']:aspectSizes['1:1'];
}
