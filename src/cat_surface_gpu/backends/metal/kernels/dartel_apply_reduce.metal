uint i=thread_position_in_grid.x;
uint H=uint(field_shape[1]),W=uint(field_shape[2]),N=H*W;
float contribution=0.0f;
if(i<N){
 uint x=i%W,y=i/W;
 uint left=y*W+(x==0?W-1:x-1),right=y*W+(x+1==W?0:x+1);
 uint up=(y==0?0:y-1)*W+x,down=(y+1==H?y:y+1)*W+x;
 float a=field[i],b=field[N+i],mu=parameters[0],center=4.0f*mu+parameters[1];
 float v0=(center*a-mu*((field[left]+field[right])+field[up]+field[down]))+hessian[i]*a+hessian[2*N+i]*b;
 float v1=(center*b-mu*((field[N+left]+field[N+right])+field[N+up]+field[N+down]))+hessian[N+i]*b+hessian[2*N+i]*a;
 output[i]=v0;output[N+i]=v1;contribution=a*v0+b*v1;
}
