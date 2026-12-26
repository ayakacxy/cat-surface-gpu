extern "C" __global__ void smooth(const float* current,const int* neighbours,
 const float* weights,const float* denominator,float* output,int n,int channels,int slots){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*channels)return;
 int row=i/channels,channel=i%channels;float center=current[i],change=0;
 for(int k=0;k<slots;++k){int j=row*slots+k;change+=(current[neighbours[j]*channels+channel]-center)*weights[j];}
 output[i]=center+change/denominator[row];
}
extern "C" __global__ void csr(const int* offsets,const int* columns,const float* entries,
 const float* vector,float* output,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float value=0;for(int k=offsets[i];k<offsets[i+1];++k)value+=entries[k]*vector[columns[k]];
 output[i]=value;
}
extern "C" __global__ void cg_update(float* solution,float* residual,const float* direction,
 const float* applied,const float* rho,const float* denominator,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float step=rho[0]/fmaxf(denominator[0],1e-30f);
 solution[i]+=step*direction[i];residual[i]-=step*applied[i];
}
extern "C" __global__ void cg_direction(float* direction,const float* residual,
 const float* rho,const float* next_rho,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 direction[i]=residual[i]+next_rho[0]/fmaxf(rho[0],1e-30f)*direction[i];
}
