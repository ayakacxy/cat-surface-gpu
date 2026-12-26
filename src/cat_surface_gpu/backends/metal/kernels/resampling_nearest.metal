int i=int(thread_position_in_grid.x),n=int(target_shape[0]);if(i>=n)return;
float3 q=float3(target[3*i],target[3*i+1],target[3*i+2]);
float3 origin=float3(parameters[0],parameters[1],parameters[2]);float cell=parameters[3];int g=64;
int3 center=clamp(int3(floor((q-origin)/cell)),int3(0),int3(g-1));
float best[4]={INFINITY,INFINITY,INFINITY,INFINITY};int ids[4]={-1,-1,-1,-1};
for(int radius=0;radius<g;++radius){
 int3 lo=max(center-int3(radius),int3(0)),hi=min(center+int3(radius),int3(g-1));
 for(int z=lo.z;z<=hi.z;++z)for(int y=lo.y;y<=hi.y;++y)for(int x=lo.x;x<=hi.x;++x){
  if(radius>0 && max(max(abs(x-center.x),abs(y-center.y)),abs(z-center.z))!=radius)continue;
  int bin=x+g*(y+g*z);
  for(int j=offsets[bin];j<offsets[bin+1];++j){
   int id=ordered[j];float3 p=float3(source[3*id],source[3*id+1],source[3*id+2]);
   float3 d=q-p;float distance=(d.x*d.x+d.y*d.y)+d.z*d.z;
   int slot=3;if(distance>best[slot] || (distance==best[slot] && id>=ids[slot]))continue;
   while(slot>0 && (distance<best[slot-1] || (distance==best[slot-1] && id<ids[slot-1]))){best[slot]=best[slot-1];ids[slot]=ids[slot-1];--slot;}
   best[slot]=distance;ids[slot]=id;
  }
 }
 float bound=INFINITY;
 for(int axis=0;axis<3;++axis){
  if(lo[axis]>0)bound=min(bound,q[axis]-(origin[axis]+float(lo[axis])*cell));
  if(hi[axis]<g-1)bound=min(bound,origin[axis]+float(hi[axis]+1)*cell-q[axis]);
 }
 // Keep a conservative FP32 margin on bucket boundaries.
 bound=max(0.0f,bound-2e-6f*max(1.0f,cell*64));
 if(ids[3]>=0 && bound*bound>best[3])break;
}
for(int k=0;k<4;++k)nearest[i*4+k]=ids[k];
