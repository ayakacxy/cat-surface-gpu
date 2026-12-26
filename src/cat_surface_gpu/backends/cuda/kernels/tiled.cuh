__device__ float3 add3(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ float3 sub3(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ float3 mul3(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
extern "C" __global__ void tiled(
 const float* points,const int* ids,const unsigned* triangles,const unsigned short* counts,
 const short* owned,const unsigned short* offsets,const unsigned short* rings,
 const signed char* selected,double strength,float* output,int W,int D,int O,int C,int R,int distance){
 int patch=blockIdx.x,lane=threadIdx.x;
 extern __shared__ float3 positions[];
 for(int i=lane;i<W;i+=blockDim.x){
  int id=ids[patch*W+i];
  positions[i]=id>=0?make_float3(points[id*3],points[id*3+1],points[id*3+2]):make_float3(0,0,0);
 }
 __syncthreads();
 for(int color=0;color<C;++color){
  int begin=offsets[patch*(C+1)+color],end=offsets[patch*(C+1)+color+1];
  for(int i=begin+lane;i<end;i+=blockDim.x){
   int row=patch*W+i;
   if(counts[row]<=1)continue;
   if(distance){
    if(!selected[ids[row]])continue;
    const double old_x = (double)positions[i].x;
    const double old_y = (double)positions[i].y;
    const double old_z = (double)positions[i].z;
    double total = 0.0;
    double weighted_x = 0.0;
    double weighted_y = 0.0;
    double weighted_z = 0.0;
    for (int slot = 0; slot < counts[row]; ++slot) {
        const int neighbour = rings[row*R+slot];
        const double x = (double)positions[neighbour].x;
        const double y = (double)positions[neighbour].y;
        const double z = (double)positions[neighbour].z;
        const double distance = fabs(x - old_x) + fabs(y - old_y) + fabs(z - old_z);
        total += distance;
        if (distance > 0.0) {
            weighted_x += distance * x;
            weighted_y += distance * y;
            weighted_z += distance * z;
        }
    }
    if (total <= 0.0) continue;
    const double inverse = 1.0 - strength;
    positions[i].x = (float)(old_x * inverse + weighted_x / total * strength);
    positions[i].y = (float)(old_y * inverse + weighted_y / total * strength);
    positions[i].z = (float)(old_z * inverse + weighted_z / total * strength);
   }else{
    float total=0;float3 weighted=make_float3(0,0,0);
    for(int k=0;k<counts[row];++k){
     unsigned packed=triangles[row*D+k];
     float3 a=positions[packed&1023u],b=positions[(packed>>10)&1023u],c=positions[packed>>20];
     float3 u=sub3(b,a),v=sub3(c,a);
     float x=u.y*v.z-u.z*v.y,y=u.z*v.x-u.x*v.z,z=u.x*v.y-u.y*v.x;
     float area=0.5f*sqrtf((x*x+y*y)+z*z);
     area=isfinite(area)?fminf(fmaxf(area,0.0f),1.0f):0.0f;
     total+=area;
     weighted.x+=area*((a.x+b.x)+c.x);
     weighted.y+=area*((a.y+b.y)+c.y);
     weighted.z+=area*((a.z+b.z)+c.z);
    }
    if(total>0){
     float inv=1.0f/(3.0f*total);
     positions[i]=make_float3(weighted.x*inv,weighted.y*inv,weighted.z*inv);
    }
   }
  }
  __syncthreads();
 }
 for(int o=lane;o<O;o+=blockDim.x){
  int i=owned[patch*O+o];if(i<0)continue;
  int v=ids[patch*W+i];float3 p=positions[i];
  output[v*3]=p.x;output[v*3+1]=p.y;output[v*3+2]=p.z;
 }
}
