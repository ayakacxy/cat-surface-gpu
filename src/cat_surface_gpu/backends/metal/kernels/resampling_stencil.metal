int i=int(thread_position_in_grid.x),n=int(target_shape[0]);if(i>=n)return;
int slots=int(incident_shape[1]);float3 q=load_point(target,i);float best=INFINITY;int face=-1;float3 weights=float3(0);
for(int k=0;k<4;++k){
 int v=nearest[i*4+k];if(v<0)continue;
 for(int j=0;j<degree[v];++j){
  int f=incident[v*slots+j];
  float4 result=closest(q,load_point(source,faces[3*f]),load_point(source,faces[3*f+1]),load_point(source,faces[3*f+2]));
  if(result.x<best){best=result.x;face=f;weights=result.yzw;}
 }
}
selected[i]=face;for(int k=0;k<3;++k)barycentric[3*i+k]=weights[k];
